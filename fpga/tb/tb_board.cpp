// Board testbench: lbm_board (lbm_top + uart_host) with its AXI ports
// (2*NL*NCU for the units, plus the host's unless it shares port 0) served
// by one shared memory with random latency (as in tb_top.cpp),
// and the UART pins driven bit by bit from a TCP socket. The host program
// (host/lbm_board.py --tcp HOST:PORT) talks to it exactly as it talks to the
// board over the serial port.
//   Vlbm_board [PORT] [SEED]      (default 5555; exits when the client leaves)
// Compile with -GDIV=d -DDIV=d (cycles per bit), -GNCU=n -DNCU=n and -DNL=l (lanes).
#include "Vlbm_board.h"
#include "verilated.h"
#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <sys/socket.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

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

static const int AW = 33, DWB = 32, NP2 = 2 * NL * NCU, NP = NP2 >= 16 ? NP2 : NP2 + 1;

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    int port = argc > 1 ? atoi(argv[1]) : 5555;
    unsigned seed = argc > 2 ? atoi(argv[2]) : 1;

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in sa{};
    sa.sin_family = AF_INET; sa.sin_port = htons(port); sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, (sockaddr *)&sa, sizeof sa) || listen(ls, 1)) { perror("socket"); return 2; }
    printf("tb_board: NCU %d, %d lanes, %d ports, DIV %d, listening on 127.0.0.1:%d\n", NCU, NL, NP, DIV, port);
    fflush(stdout);
    int cs = accept(ls, nullptr, nullptr);
    setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    fcntl(cs, F_SETFL, O_NONBLOCK);

    Vlbm_board *t = new Vlbm_board;
    std::mt19937 rng(seed);
    auto chance = [&](int pct) { return (int)(rng() % 100) < pct; };
    Mem mem;
    uint64_t now = 0;
    struct Burst { uint64_t addr; int beats, done; uint64_t due; };
    struct Port { std::deque<Burst> rq, wq; std::deque<uint64_t> bq; };
    std::vector<Port> P(NP);
    bool fail = false;

    // UART: bytes from the socket go out on rxd, bytes on txd go back
    std::deque<uint8_t> rxq;          // to the FPGA
    std::vector<uint8_t> txq;         // to the host
    int rx_bit = -1, rx_cnt = 0; uint8_t rx_byte = 0;    // driving rxd
    int tx_bit = -1, tx_cnt = 0; uint8_t tx_sh = 0;      // sampling txd
    int div = DIV;                    // the host does not change the rate over TCP
    t->uart_rxd = 1;
    t->i2c_scl_i = 3; t->i2c_sda_i = 3;   // I2C buses idle (no slaves here)

    auto tick = [&]() {
        t->clk = 0;
        std::vector<char> rv(NP, 0);
        for (int p = 0; p < NP; p++) {
            Port &q = P[p];
            setb(t->m_arready, p, 1, q.rq.size() < 8u && chance(70));
            rv[p] = !q.rq.empty() && q.rq.front().due <= now && chance(85);
            setb(t->m_rvalid, p, 1, rv[p]);
            setb(t->m_rresp, 2 * p, 2, 0);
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
            setb(t->m_awready, p, 1, q.wq.size() < 8u && chance(70));
            setb(t->m_wready, p, 1, !q.wq.empty() && chance(80));
            setb(t->m_bvalid, p, 1, !q.bq.empty() && q.bq.front() <= now);
            setb(t->m_bresp, 2 * p, 2, 0);
        }
        t->eval();
        for (int p = 0; p < NP; p++) {
            Port &q = P[p];
            if (getb(t->m_arvalid, p, 1) && getb(t->m_arready, p, 1))
                q.rq.push_back({getb(t->m_araddr, p * AW, AW), (int)getb(t->m_arlen, p * 8, 8) + 1, 0,
                                now + 20 + rng() % 40});
            if (rv[p] && getb(t->m_rready, p, 1))
                if (++q.rq.front().done == q.rq.front().beats) q.rq.pop_front();
            if (getb(t->m_awvalid, p, 1) && getb(t->m_awready, p, 1))
                q.wq.push_back({getb(t->m_awaddr, p * AW, AW), (int)getb(t->m_awlen, p * 8, 8) + 1, 0, 0});
            if (getb(t->m_wvalid, p, 1) && getb(t->m_wready, p, 1)) {
                if (q.wq.empty()) { printf("W before AW on port %d (not modelled)\n", p); fail = true; continue; }
                Burst &b = q.wq.front();
                uint8_t buf[DWB];
                for (int w = 0; w < 8; w++) {
                    uint32_t x = (uint32_t)getb(t->m_wdata, p * 256 + 32 * w, 32);
                    memcpy(buf + 4 * w, &x, 4);
                }
                mem.wr(b.addr + (uint64_t)b.done * DWB, buf, DWB);
                bool last = ++b.done == b.beats;
                if ((bool)getb(t->m_wlast, p, 1) != last) { printf("wlast mismatch port %d\n", p); fail = true; }
                if (last) { q.wq.pop_front(); q.bq.push_back(now + 5 + rng() % 20); }
            }
            if (getb(t->m_bvalid, p, 1) && getb(t->m_bready, p, 1)) q.bq.pop_front();
        }
        // UART, host -> FPGA: 8N1 at div cycles per bit
        if (rx_bit < 0 && !rxq.empty()) { rx_byte = rxq.front(); rxq.pop_front(); rx_bit = 0; rx_cnt = div; }
        if (rx_bit >= 0) {
            t->uart_rxd = rx_bit == 0 ? 0 : rx_bit <= 8 ? (rx_byte >> (rx_bit - 1)) & 1 : 1;
            if (--rx_cnt == 0) { rx_cnt = div; if (++rx_bit == 10) rx_bit = -1; }
        } else t->uart_rxd = 1;
        // FPGA -> host: sample in the middle of each bit
        if (tx_bit < 0) {
            if (!t->uart_txd) { tx_bit = 0; tx_cnt = div / 2; }
        } else if (--tx_cnt == 0) {
            tx_cnt = div;
            if (tx_bit >= 1 && tx_bit <= 8) tx_sh = (tx_sh >> 1) | (t->uart_txd ? 0x80 : 0);
            if (tx_bit == 9) {
                if (!t->uart_txd) { printf("framing error on txd\n"); fail = true; }
                txq.push_back(tx_sh); tx_bit = -1;
            } else tx_bit++;
        }
        t->clk = 1; t->eval();
        now++;
    };

    t->rst = 1; t->hbm_ready = 0;
    for (int i = 0; i < 10; i++) { t->clk = 0; t->eval(); t->clk = 1; t->eval(); }
    t->rst = 0;
    for (int i = 0; i < 100; i++) tick();
    t->hbm_ready = 1;
    bool open_ = true;
    while (open_ && !fail) {
        for (int i = 0; i < 256; i++) tick();
        if (rxq.size() < 4096) {
            uint8_t buf[4096];
            ssize_t n = recv(cs, buf, sizeof buf - rxq.size(), 0);
            if (n > 0) rxq.insert(rxq.end(), buf, buf + n);
            else if (n == 0) open_ = false;
            else if (errno != EAGAIN && errno != EWOULDBLOCK) open_ = false;
        }
        if (!txq.empty()) {
            ssize_t n = send(cs, txq.data(), txq.size(), 0);
            if (n > 0) txq.erase(txq.begin(), txq.begin() + n);
        }
    }
    printf("tb_board: %s after %llu cycles\n", fail ? "FAIL" : "client left", (unsigned long long)now);
    close(cs); close(ls);
    delete t;
    return fail ? 1 : 0;
}
