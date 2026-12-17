// Testbench of lbm_top: NCU compute units on 2*NL*NCU AXI4 ports (NL lanes
// per buffer: beat j of each record in lane j, one pseudo-channel each), each with its
// own random latency and back-pressure, over one shared memory (as the HBM
// switch gives every port the whole address space). The host part splits
// the lattice in slabs, writes the registers over AXI4-Lite, runs the steps,
// gathers the slabs and compares with the reference model's final.bin.
//   Vlbm_top DIR [SEED]     (DIR holds init.bin, consts.txt, final.bin)
// TB_IDEAL=1: memory always ready, fixed latency (throughput).
// TB_DDR=R: all ports share one memory channel that moves at most R
// data beats (read or write, 32 bytes) per cycle on average, as the DDR4
// behind the interconnect: a credit of R per cycle (capped at 4R), one per
// beat granted, ports served in rotating order. The channel keeps one
// direction for up to TB_DDR_GROUP beats (default 32) while that direction
// has work (a due read burst; a write with its data valid) and moves, and a
// change of direction costs TB_DDR_TA beats (default 4), the bus turnaround. Per-port random latency and back-pressure stay.
// Packed rows (consts "pack 1", lbm_top PACK = 1): the images are ny regions
// of row_beats beats with the beats used per row in IMAGE.bin.len; the
// lengths go to the units' tables, and the result is compared row by row:
// same length, same beats up to it.
// Tile reference (consts "ref", lbm_top REF = 1): the bitstream must have INFO bit 26; REFC gets the mode and the
// period K; tables 1-2 of sig.bin (sigma_dec, sigma_enc of the start state,
// the low 20 bits of each int32) are loaded through SIG_SEL / SIG_DATA, and
// after the run the unit's two tables are read back and compared with
// tables 3-4 (the final state). A REF bitstream with an image without the
// reference runs with mode 0 (sigma = 0).
#include "Vlbm_top.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

// ---- bit fields of Verilator signals (scalars or VlWide)
template <class T> static uint64_t getb(const T &v, int lsb, int w)
{
    if constexpr (std::is_integral_v<T>) {
        return (uint64_t)(v >> lsb) & (w == 64 ? ~0ULL : ((1ULL << w) - 1));
    } else {
        uint64_t r = 0;
        for (int i = 0; i < w; i++) {
            int b = lsb + i;
            r |= (uint64_t)((v[b / 32] >> (b % 32)) & 1) << i;
        }
        return r;
    }
}
template <class T> static void setb(T &v, int lsb, int w, uint64_t x)
{
    if constexpr (std::is_integral_v<T>) {
        T m = (T)((w == 64 ? ~0ULL : ((1ULL << w) - 1)) << lsb);
        v = (T)((v & ~m) | (((T)x << lsb) & m));
    } else {
        for (int i = 0; i < w; i++) {
            int b = lsb + i;
            uint32_t bit = (x >> i) & 1;
            v[b / 32] = (v[b / 32] & ~(1u << (b % 32))) | (bit << (b % 32));
        }
    }
}

// ---- sparse memory
struct Mem {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;
    static const uint64_t PS = 1 << 16;
    uint8_t *at(uint64_t a)
    {
        auto &p = pages[a / PS];
        if (p.empty()) {   // memory never written: 0xa5 bytes, or the word in TB_MEM_FILL
            static const char *fe = getenv("TB_MEM_FILL");
            static const uint32_t fw = fe ? (uint32_t)strtoul(fe, nullptr, 0) : 0xa5a5a5a5u;
            p.resize(PS);
            for (uint64_t i = 0; i < PS; i++) p[i] = (uint8_t)(fw >> (8 * (i % 4)));
        }
        return &p[a % PS];
    }
    void wr(uint64_t a, const uint8_t *s, size_t n) { for (size_t i = 0; i < n; i++) *at(a + i) = s[i]; }
    void rd(uint64_t a, uint8_t *d, size_t n) { for (size_t i = 0; i < n; i++) d[i] = *at(a + i); }
};

static std::vector<uint8_t> load(const std::string &p)
{
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(2); }
    std::vector<uint8_t> v;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + n);
    fclose(f);
    return v;
}

static const int AW = 34, DWB = 32;

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    if (argc < 2) { fprintf(stderr, "usage: %s DIR [SEED]\n", argv[0]); return 2; }
    std::string dir = argv[1];
    unsigned seed = argc > 2 ? atoi(argv[2]) : 1;
    const bool ideal = getenv("TB_IDEAL") != nullptr;
    const double ddr = getenv("TB_DDR") ? atof(getenv("TB_DDR")) : 0.0;
    // read latency: TB_LAT_BASE + uniform [0, TB_LAT_RAND) cycles (default 20 + [0, 40))
    const uint64_t lat_base = getenv("TB_LAT_BASE") ? atoi(getenv("TB_LAT_BASE")) : 20;
    const uint64_t lat_rand = getenv("TB_LAT_RAND") ? atoi(getenv("TB_LAT_RAND")) : 40;
    uint64_t ws_len = 0, ws_every = 1;
    if (getenv("TB_WSTALL")) sscanf(getenv("TB_WSTALL"), "%lu,%lu", &ws_len, &ws_every);
    const int ddr_group = getenv("TB_DDR_GROUP") ? atoi(getenv("TB_DDR_GROUP")) : 32;
    const double ddr_ta = getenv("TB_DDR_TA") ? atof(getenv("TB_DDR_TA")) : 4.0;
    double credit = 0.0;
    int ddr_dir = 0, ddr_run = 0, ddr_stall = 0;  // 0 read, 1 write; beats in this direction; cycles without one
    long ddr_switch = 0;
    std::map<std::string, uint64_t> K;
    {
        FILE *f = fopen((dir + "/consts.txt").c_str(), "r");
        if (!f) { perror("consts.txt"); return 2; }
        char k[64], v[64];
        while (fscanf(f, "%63s %63s", k, v) == 2) K[k] = strtoull(v, nullptr, 0);
        fclose(f);
    }
    auto init = load(dir + "/init.bin"), fin = load(dir + "/final.bin");
    const int nx = K["nx"], ny = K["ny"], nz = K["nz"], RW = K["record_words"], Q = K["Q"];
    const long steps = K["steps"];
    const bool d3 = nz > 1 || Q == 19;
    const bool pack = K["pack"] != 0;
    const uint64_t RBY = RW * 4, RBP = K["row_beats"];
    const uint64_t bytes = pack ? (uint64_t)ny * RBP * DWB : (uint64_t)nx * ny * nz * RBY;
    std::vector<long> ilen, flen;
    if (pack) {
        auto rd_len = [&](const std::string &p, std::vector<long> &v) {
            FILE *f = fopen(p.c_str(), "r");
            if (!f) { perror(p.c_str()); exit(2); }
            long x;
            while (fscanf(f, "%ld", &x) == 1) v.push_back(x);
            fclose(f);
            if ((int)v.size() != ny) { fprintf(stderr, "%s: %zu rows\n", p.c_str(), v.size()); exit(2); }
        };
        rd_len(dir + "/init.bin.len", ilen); rd_len(dir + "/final.bin.len", flen);
    }
    if (init.size() != bytes || fin.size() != bytes) { fprintf(stderr, "image size\n"); return 2; }

    Vlbm_top *t = new Vlbm_top;
    std::mt19937 rng(seed);
    auto chance = [&](int pct) { return ideal || (int)(rng() % 100) < pct; };
    Mem mem;
    uint64_t now = 0;

    // ---- per-port AXI slave state
    struct Burst { uint64_t addr; int beats, done; uint64_t due; };
    struct Port { std::deque<Burst> rq, wq; std::deque<uint64_t> bq; long rbeats = 0, wbeats = 0; };
    int NCU = 0;   // from the INFO register
    uint32_t info = 0;
    const int NL = pack ? 1 : RBY / DWB;   // lanes = beats per record (packed rows: one)
    std::vector<Port> P;
    bool fail = false;

    auto tick = [&]() {
        t->clk = 0;
        int np = 2 * NL * NCU;
        std::vector<char> rv(np, 0), wg(np, 1);
        bool granted = false;   // the channel granted a beat this cycle
        // TB_WSTALL=LEN,EVERY: no write beat is taken for LEN cycles out of every EVERY
        const bool wstall = ws_len > 0 && (now % ws_every) < ws_len;
        if (ddr > 0) {   // shared channel: grant reads (rv) and writes (wg) out of the credit
            std::fill(wg.begin(), wg.end(), 0);
            credit = std::min(credit + ddr, 4 * ddr);
            bool rw[2] = {false, false};
            for (int p = 0; p < np; p++) {
                rw[0] |= !P[p].rq.empty() && P[p].rq.front().due <= now;
                rw[1] |= !P[p].wq.empty() && getb(t->m_wvalid, p, 1);
            }
            if (rw[0] || rw[1]) {
                // keep the direction while it has work, for up to ddr_group beats,
                // unless 4 cycles of grants moved nothing (its beats wait on the other)
                int want = rw[ddr_dir] && ((ddr_run < ddr_group && ddr_stall < 4) || !rw[!ddr_dir]) ? ddr_dir : !ddr_dir;
                if (want != ddr_dir) { ddr_dir = want; ddr_run = 0; ddr_stall = 0; credit -= ddr_ta; ddr_switch++; }
                for (int i = 0; i < np && credit >= 1.0; i++) {
                    int p = (int)((now + i) % np);
                    bool can = ddr_dir == 0 ? !P[p].rq.empty() && P[p].rq.front().due <= now && chance(85)
                                            : !P[p].wq.empty() && chance(80);
                    if (!can) continue;
                    (ddr_dir == 0 ? rv[p] : wg[p]) = 1;
                    credit -= 1.0;
                    granted = true;
                }
            }
        }
        for (int p = 0; p < np; p++) {
            Port &q = P[p];
            setb(t->m_arready, p, 1, q.rq.size() < (ideal ? 64u : 8u) && chance(70));
            if (ddr <= 0) rv[p] = !q.rq.empty() && q.rq.front().due <= now && chance(85);
            setb(t->m_rvalid, p, 1, rv[p]);
            if (rv[p]) {
                Burst &b = q.rq.front();
                uint8_t buf[DWB];
                mem.rd(b.addr + (uint64_t)b.done * DWB, buf, DWB);
                for (int w = 0; w < 8; w++) {
                    uint32_t x; memcpy(&x, buf + 4 * w, 4);
                    setb(t->m_rdata, p * 256 + 32 * w, 32, x);
                }
                setb(t->m_rlast, p, 1, b.done == b.beats - 1);
            }
            setb(t->m_awready, p, 1, q.wq.size() < (ideal ? 64u : 8u) && chance(70));
            setb(t->m_wready, p, 1, !q.wq.empty() && (ddr > 0 ? wg[p] : chance(80)) && !wstall);
            setb(t->m_bvalid, p, 1, !q.bq.empty() && q.bq.front() <= now);
        }
        t->eval();
        bool moved = false;
        for (int p = 0; p < np; p++) {
            Port &q = P[p];
            if (getb(t->m_arvalid, p, 1) && getb(t->m_arready, p, 1))
                q.rq.push_back({getb(t->m_araddr, p * AW, AW), (int)getb(t->m_arlen, p * 8, 8) + 1, 0,
                                now + lat_base + (ideal ? 0 : rng() % lat_rand)});
            if (ddr > 0 && rv[p] && !getb(t->m_rready, p, 1)) credit += 1.0;
            if (ddr > 0 && wg[p] && !q.wq.empty() && !getb(t->m_wvalid, p, 1)) credit += 1.0;
            if (ddr > 0 && ((rv[p] && getb(t->m_rready, p, 1)) || (wg[p] && getb(t->m_wvalid, p, 1)))) ddr_run++, moved = true;
            if (rv[p] && getb(t->m_rready, p, 1)) {
                q.rbeats++;
                if (++q.rq.front().done == q.rq.front().beats) q.rq.pop_front();
            }
            if (getb(t->m_awvalid, p, 1) && getb(t->m_awready, p, 1))
                q.wq.push_back({getb(t->m_awaddr, p * AW, AW), (int)getb(t->m_awlen, p * 8, 8) + 1, 0, 0});
            if (getb(t->m_wvalid, p, 1) && getb(t->m_wready, p, 1)) {
                Burst &b = q.wq.front();
                uint8_t buf[DWB];
                for (int w = 0; w < 8; w++) {
                    uint32_t x = (uint32_t)getb(t->m_wdata, p * 256 + 32 * w, 32);
                    memcpy(buf + 4 * w, &x, 4);
                }
                mem.wr(b.addr + (uint64_t)b.done * DWB, buf, DWB);
                bool last = ++b.done == b.beats;
                if ((bool)getb(t->m_wlast, p, 1) != last) { printf("wlast mismatch port %d\n", p); fail = true; }
                q.wbeats++;
                if (last) { q.wq.pop_front(); q.bq.push_back(now + 5 + (ideal ? 0 : rng() % 20)); }
            }
            if (getb(t->m_bvalid, p, 1) && getb(t->m_bready, p, 1)) q.bq.pop_front();
        }
        if (moved) ddr_stall = 0;
        else if (granted) ddr_stall++;     // granted beats that did not move; waiting for credit is not a stall
        t->clk = 1; t->eval();
        now++;
    };

    // ---- AXI4-Lite access (one at a time)
    auto lite_wr = [&](uint32_t a, uint32_t d) {
        t->s_awaddr = a; t->s_wdata = d; t->s_awvalid = 1; t->s_wvalid = 1; t->s_bready = 1;
        for (;;) { t->clk = 0; t->eval(); bool hs = t->s_awready; tick(); if (hs) break; }
        t->s_awvalid = 0; t->s_wvalid = 0;
        while (!t->s_bvalid) tick();
        tick();
    };
    auto lite_rd = [&](uint32_t a) -> uint32_t {
        t->s_araddr = a; t->s_arvalid = 1; t->s_rready = 1;
        for (;;) { t->clk = 0; t->eval(); bool hs = t->s_arready; tick(); if (hs) break; }
        t->s_arvalid = 0;
        while (!t->s_rvalid) tick();
        uint32_t v = t->s_rdata;
        tick();
        return v;
    };

    // reset (no ports serviced yet: NCU unknown, all valids are low in reset)
    t->rst = 1;
    for (int i = 0; i < 5; i++) { t->clk = 0; t->eval(); t->clk = 1; t->eval(); }
    t->rst = 0;
    t->clk = 0; t->eval();
    {
        // INFO without servicing the ports
        t->s_araddr = 0x03C; t->s_arvalid = 1; t->s_rready = 1;
        t->clk = 0; t->eval(); t->clk = 1; t->eval();
        t->s_arvalid = 0;
        t->clk = 0; t->eval();
        info = t->s_rdata;
        NCU = info & 0xff;
        t->clk = 1; t->eval();
    }
    P.resize(2 * NL * NCU);

    // ---- slabs along the slowest axis; each buffer in NL lanes, one
    // pseudo-channel each: beat j of cell c at base + j * PCSZ + c * 32
    const int L = d3 ? nz : ny;                       // slab axis length
    const uint64_t CU = (uint64_t)nx * (d3 ? ny : 1); // cells of a row/plane
    const uint64_t U = pack ? RBP * DWB : CU * DWB;   // bytes of a row/plane in one lane
    const uint64_t PCSZ = 1ULL << 28;                 // 256 MB per pseudo-channel
    std::vector<int> nloc(NCU), o(NCU);
    std::vector<uint64_t> A(NCU), B(NCU);
    auto put = [&](uint64_t base, const uint8_t *src, uint64_t cells) {
        for (uint64_t c = 0; c < cells; c++)
            for (int j = 0; j < NL; j++) mem.wr(base + j * PCSZ + c * DWB, src + c * RBY + j * DWB, DWB);
    };
    auto get = [&](uint64_t base, uint8_t *dst, uint64_t cells) {
        for (uint64_t c = 0; c < cells; c++)
            for (int j = 0; j < NL; j++) mem.rd(base + j * PCSZ + c * DWB, dst + c * RBY + j * DWB, DWB);
    };
    // Slab split: with the tile reference (consts "ref") the
    // boundaries fall on multiples of ref_tile rows: the ceil(L / B) rows of
    // tiles are split as evenly as the rows are without it, and only the
    // top slab may end in a partial row of tiles. Without it (TB = 1) this
    // is the split without it.
    const int TB = (K.count("ref") && K["ref"]) ? (int)K["ref_tile"] : 1;
    const int NTR = (L + TB - 1) / TB;
    for (int k = 0, acc = 0; k < NCU; k++) {
        nloc[k] = (NTR / NCU + (k < NTR % NCU ? 1 : 0)) * TB;
        if (acc + nloc[k] > L) nloc[k] = L - acc;
        if (TB > 1 && nloc[k] <= 0) { fprintf(stderr, "%d rows of tiles for %d units\n", NTR, NCU); return 2; }
        o[k] = acc; acc += nloc[k];
        A[k] = (uint64_t)(2 * NL * k) * PCSZ;
        B[k] = A[k] + (uint64_t)NL * PCSZ;
        if (pack) mem.wr(A[k], init.data() + o[k] * U, nloc[k] * U);
        else put(A[k], init.data() + o[k] * CU * RBY, nloc[k] * CU);
    }
    if (getenv("TB_SPLIT_ONLY")) {      // print the slabs (first row, rows) and stop
        printf("SPLIT units=%d tile=%d rows=%d:", NCU, TB, L);
        for (int k = 0; k < NCU; k++) printf(" %d+%d", o[k], nloc[k]);
        printf("\n");
        return 0;
    }
    auto w64 = [&](uint32_t a, uint64_t v) { lite_wr(a, (uint32_t)v); lite_wr(a + 4, (uint32_t)(v >> 32)); };
    lite_wr(0x010, steps); lite_wr(0x014, nx); lite_wr(0x018, ny);
    lite_wr(0x01C, K["omega"]); lite_wr(0x020, K["cs"]);
    for (int k = 0; k < 3; k++) {
        lite_wr(0x024 + 4 * k, K["halfF" + std::to_string(k)]);
        lite_wr(0x030 + 4 * k, K["F" + std::to_string(k)]);
    }
    for (int q = 0; q < Q; q++) lite_wr(0x040 + 4 * q, K["cF" + std::to_string(q)]);
    for (int k = 0; k < NCU; k++) {
        int km = (k + NCU - 1) % NCU, kp = (k + 1) % NCU;
        uint32_t b = 0x100 + 0x40 * k;
        lite_wr(b, nloc[k]);
        w64(b + 0x08, A[k]); w64(b + 0x10, B[k]);
        w64(b + 0x18, A[km] + (uint64_t)(nloc[km] - 1) * U); w64(b + 0x20, A[kp]);
        w64(b + 0x28, B[km] + (uint64_t)(nloc[km] - 1) * U); w64(b + 0x30, B[kp]);
        lite_wr(b + 0x38, (uint32_t)(o[k] * CU));   // mx: first cell of the slab
    }
    if (K["mx"]) {      // storage mx (model/lbmref.c sim_step_mx)
        lite_wr(0x0A0, K["E"]); lite_wr(0x0A4, K["step0"]);
        w64(0x0A8, K["Fx18"]); w64(0x0B0, K["Fy18"]);
        for (int q = 0; q < 9; q++) lite_wr(0x0C0 + 4 * q, (uint32_t)K["mwk1_" + std::to_string(q)]);
    }
    // tile reference: mode, period and the two tables of the start state
    const bool ref = K.count("ref") && K["ref"];
    const bool hw_ref = (info >> 26) & 1;
    std::vector<int32_t> sig;
    long ntx = 0, nty = 0;
    if (ref && !hw_ref) { printf("the image has the tile reference, the bitstream has REF = 0\nFAIL\n"); return 1; }
    if (ref) {
        if (K["ref_tile"] != 4) { printf("ref_tile %lu: the RTL has B = 4\nFAIL\n", (unsigned long)K["ref_tile"]); return 1; }
        ntx = K["ref_tiles_x"]; nty = K["ref_tiles_y"];
        auto sb = load(dir + "/sig.bin");
        if ((long)sb.size() != 4 * 9 * 4 * ntx * nty) { fprintf(stderr, "sig.bin size\n"); return 2; }
        sig.resize(sb.size() / 4);
        memcpy(sig.data(), sb.data(), sb.size());
        lite_wr(0x0B8, (uint32_t)(K["ref_every"] & 15) | (uint32_t)(K["ref"] & 3) << 8);
        bool first = true;
        for (int tab = 0; tab < 2; tab++)
            for (long ty = 0; ty < nty; ty++)
                for (long tx = 0; tx < ntx; tx++) {
                    lite_wr(0x0F8, (first ? 1u << 31 : 0u) | (uint32_t)tab << 28 | (uint32_t)ty << 12 | (uint32_t)tx);
                    first = false;
                    const int32_t *v = &sig[((long)tab * ntx * nty + ty * ntx + tx) * 9];
                    for (int q = 0; q < 9; q++) lite_wr(0x0FC, (uint32_t)v[q] & 0xfffff);
                }
    } else if (hw_ref)
        lite_wr(0x0B8, 4);  // mode 0
    if (pack)           // row lengths of buffer A, after every NLOC
        for (int k = 0; k < NCU; k++)
            for (int i = 0; i < nloc[k]; i++) {
                lite_wr(0x0F0, ((uint32_t)k << 24) | (uint32_t)i);
                lite_wr(0x0F4, (uint32_t)ilen[o[k] + i]);
            }
    uint64_t t0 = now;
    lite_wr(0x000, 1);
    uint64_t limit = now + (uint64_t)(steps + 1) * nx * ny * nz * 80 / NCU + 200000;
    while (!(lite_rd(0x004) & 2) && now < limit)
        for (int i = 0; i < 64; i++) tick();
    if (now >= limit) { printf("TIMEOUT\n"); return 1; }
    if (ddr > 0) printf("shared channel: %.2f beats/cycle, group %d, turnaround %.1f, %ld direction changes\n",
                        ddr, ddr_group, ddr_ta, ddr_switch);
    uint64_t cyc = lite_rd(0x008) | ((uint64_t)lite_rd(0x00C) << 32);
    (void)t0;
    // the hardware's beat counters (RBEATS, WBEATS) against the model's ports
    const long hrb = (long)(lite_rd(0x090) | ((uint64_t)lite_rd(0x094) << 32));
    const long hwb = (long)(lite_rd(0x098) | ((uint64_t)lite_rd(0x09C) << 32));
    auto counters_ok = [&](long rb, long wb) {
        if (hrb == rb && hwb == wb) return true;
        printf("MISMATCH beat counters: rtl read %ld write %ld, testbench read %ld write %ld\n", hrb, hwb, rb, wb);
        return false;
    };
    // tile reference: both final tables against tables 3-4 of sig.bin
    long sig_bad[2] = {0, 0};
    bool ref_err = false;
    if (ref) {
        for (int tab = 0; tab < 2; tab++)
            for (long ty = 0; ty < nty; ty++)
                for (long tx = 0; tx < ntx; tx++) {
                    lite_wr(0x0F8, (uint32_t)tab << 28 | (uint32_t)ty << 12 | (uint32_t)tx);
                    for (int c = 0; c < 8; c++) tick();
                    const int32_t *v = &sig[((long)(2 + tab) * ntx * nty + ty * ntx + tx) * 9];
                    for (int q = 0; q < 9; q++) {
                        int32_t x = (int32_t)lite_rd(0x0FC);
                        if (x != v[q] && sig_bad[tab]++ < (getenv("TB_SIGV") ? 100000 : 10))
                            printf("MISMATCH sigma_%s tile (%ld,%ld) q %d: rtl %d model %d\n",
                                   tab ? "enc" : "dec", tx, ty, q, x, v[q]);
                    }
                }
        ref_err = (lite_rd(0x004) >> 3) & 1;
        printf("tile reference: mode %lu, K %lu, %ld x %ld tiles; sigma_dec %ld values differ, sigma_enc %ld values differ%s\n",
               (unsigned long)K["ref"], (unsigned long)K["ref_every"], ntx, nty, sig_bad[0], sig_bad[1],
               ref_err ? "; tile reference error flag set" : "");
    }
    const bool ref_ok = !sig_bad[0] && !sig_bad[1] && !ref_err;

    if (pack) {
        // ---- packed: the table of the final buffer, then the beats used
        long bad = 0, rows_bad = 0;
        const int fb = steps % 2;
        std::vector<uint8_t> dump(bytes, 0);   // TB_DUMP=path: the RTL's final image
        for (int k = 0; k < NCU; k++)
            for (int i = 0; i < nloc[k]; i++) {
                int y = o[k] + i;
                lite_wr(0x0F0, ((uint32_t)k << 24) | ((uint32_t)fb << 16) | (uint32_t)i);
                for (int c = 0; c < 8; c++) tick();
                long len = lite_rd(0x0F4);
                if (len != flen[y]) {
                    if (rows_bad++ < 10) printf("MISMATCH row %d: length rtl %ld model %ld\n", y, len, flen[y]);
                    continue;
                }
                std::vector<uint8_t> r(len * DWB);
                mem.rd((fb ? B[k] : A[k]) + (uint64_t)i * U, r.data(), r.size());
                memcpy(dump.data() + (uint64_t)y * U, r.data(), r.size());
                for (long w = 0; w < len * DWB / 4; w++) {
                    uint32_t x, z;
                    memcpy(&x, r.data() + 4 * w, 4);
                    memcpy(&z, fin.data() + (uint64_t)y * U + 4 * w, 4);
                    if (x != z && bad++ < 10)
                        printf("MISMATCH row %d beat %ld word %ld: rtl %08x model %08x\n", y, w / 8, w % 8, x, z);
                }
            }
        if (getenv("TB_DUMP")) {
            FILE *df = fopen(getenv("TB_DUMP"), "wb");
            if (df) { fwrite(dump.data(), 1, bytes, df); fclose(df); }
        }
        long rb = 0, wb = 0, used = 0;
        for (auto &q : P) { rb += q.rbeats; wb += q.wbeats; }
        for (long l : flen) used += l;
        double cells = (double)steps * nx * ny;
        double cpc = (double)cyc / cells;
        printf("%s: %dx%d packed, %d units, %ld steps, %llu cycles (%.3f cycles/cell/step, %.3f per unit), "
               "read %ld write %ld beats (%.2f bytes per update), final %.2f bits per cell; %ld rows with a different length, %ld words differ\n",
               dir.c_str(), nx, ny, NCU, steps, (unsigned long long)cyc, cpc, cpc * NCU, rb, wb,
               (rb + wb) * (double)DWB / cells, used * 256.0 / ((double)nx * ny), rows_bad, bad);
        bool ok = !bad && !rows_bad && !fail && counters_ok(rb, wb) && ref_ok;
        if (lite_rd(0x004) & 4) { printf("encoder error flag set\n"); ok = false; }
        printf(ok ? "PASS\n" : "FAIL\n");
        delete t;
        return ok ? 0 : 1;
    }

    // ---- gather and compare
    std::vector<uint8_t> res(bytes);
    for (int k = 0; k < NCU; k++)
        get((steps % 2) ? B[k] : A[k], res.data() + o[k] * CU * RBY, nloc[k] * CU);
    if (getenv("TB_DUMP")) {    // TB_DUMP=path: the RTL's final image
        FILE *df = fopen(getenv("TB_DUMP"), "wb");
        if (df) { fwrite(res.data(), 1, bytes, df); fclose(df); }
    }
    long bad = 0, words = bytes / 4;
    for (long i = 0; i < words; i++) {
        uint32_t x, y;
        memcpy(&x, res.data() + 4 * i, 4); memcpy(&y, fin.data() + 4 * i, 4);
        if (x != y && bad++ < 10) {
            long cell = i / RW;
            printf("MISMATCH cell (%ld,%ld,%ld) word %ld: rtl %08x model %08x\n",
                   cell % nx, cell / nx % ny, cell / nx / ny, i % RW, x, y);
        }
    }
    long rb = 0, wb = 0;
    for (auto &q : P) { rb += q.rbeats; wb += q.wbeats; }
    double cpc = (double)cyc / ((double)steps * nx * ny * nz);
    printf("%s: %dx%dx%d, %d units, %ld steps, %llu cycles (%.3f cycles/cell/step, %.3f per unit), read %ld write %ld beats; %ld words differ\n",
           dir.c_str(), nx, ny, nz, NCU, steps, (unsigned long long)cyc, cpc, cpc * NCU, rb, wb, bad);
    bool ok = !bad && !fail && counters_ok(rb, wb);
    if (K["mx"] && (lite_rd(0x004) & 4)) { printf("encoder error flag set\n"); ok = false; }
    printf(ok ? "PASS\n" : "FAIL\n");
    delete t;
    return ok ? 0 : 1;
}
