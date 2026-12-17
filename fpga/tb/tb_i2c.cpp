// Test of rtl/i2c_byte.sv against a bit-level model of the I2C slaves the
// host reads on the VCU128: a PCA9544A-like
// switch at 0x75 (one control byte) and an INA226-like device at 0x40
// (register pointer, 16-bit registers, MSB first). The bus is wired-AND;
// the slaves can stretch SCL, and a second master can pull SDA low.
//   tb/build_i2c.sh   (builds and runs; prints PASS or FAIL)
#include "Vi2c_byte.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <map>

static Vi2c_byte* m;
static uint64_t cyc = 0;

// ---------------------------------------------------------------- slaves
struct Slaves {
    enum Mode { IDLE, RX, TX } mode = IDLE;
    int bit = 0;              // bit of the frame being clocked, 0..8
    uint8_t sh = 0;           // byte being received / sent
    bool addr_phase = false, addressed = false, rd = false;
    int dev = -1;             // 0x75 or 0x40
    bool ptr_set = false; uint8_t ptr = 0; int wcount = 0;
    uint8_t mux = 0;
    std::map<int, uint16_t> reg{{0, 0x4127}, {1, 0x0123}, {2, 0x02A0}, {5, 0x0800}};
    uint16_t wval = 0;
    int rdbyte = 0;
    bool sda_low = false, scl_low = false;
    int stretch_left = 0, stretch = 0;
    bool prev_scl = true, prev_sda = true;
    int starts = 0, stops = 0;

    uint8_t next_tx() {
        if (dev == 0x75) return mux;
        uint16_t v = reg.count(ptr) ? reg[ptr] : 0xFFFF;
        uint8_t b = rdbyte == 0 ? v >> 8 : v & 0xFF;
        rdbyte ^= 1;
        return b;
    }
    void byte_done() {             // a received byte has been acknowledged (or not)
        if (addr_phase) {
            addr_phase = false;
            int a = sh >> 1; rd = sh & 1;
            dev = (a == 0x75 || a == 0x40) ? a : -1;
            addressed = dev >= 0;
            if (addressed && rd) { mode = TX; rdbyte = 0; sh = next_tx(); }
            else mode = addressed ? RX : IDLE;
            wcount = 0;
            return;
        }
        if (dev == 0x75) mux = sh;
        else if (dev == 0x40) {
            if (wcount == 0) { ptr = sh; ptr_set = true; }
            else if (wcount == 1) wval = sh << 8;
            else if (wcount == 2) { wval |= sh; reg[ptr] = wval; }
            wcount++;
        }
    }
    void step(bool scl, bool sda) {
        if (stretch_left > 0 && --stretch_left == 0) scl_low = false;
        if (scl && prev_scl && prev_sda && !sda) {          // START
            starts++; mode = RX; bit = 0; addr_phase = true; addressed = false; sda_low = false;
        } else if (scl && prev_scl && !prev_sda && sda) {   // STOP
            stops++; mode = IDLE; sda_low = false;
        } else if (scl && !prev_scl && mode != IDLE) {       // rising: sample bit `bit`
            if (mode == RX && bit < 8) sh = (sh << 1) | sda;
            if (mode == TX && bit == 8 && sda) mode = IDLE;  // master NACK: done
            bit++;
        } else if (!scl && prev_scl && mode != IDLE && bit > 0) { // falling: drive next
            if (mode == RX) {
                if (bit == 8) sda_low = addr_phase ? ((sh >> 1) == 0x75 || (sh >> 1) == 0x40) : true;
                else if (bit == 9) {
                    sda_low = false; bit = 0; byte_done();
                    if (stretch) { scl_low = true; stretch_left = stretch; }
                    if (mode == TX) sda_low = !(sh & 0x80);
                }
            } else if (mode == TX) {
                if (bit < 8) sda_low = !((sh >> (7 - bit)) & 1);
                else if (bit == 8) sda_low = false;          // master's ACK bit
                else if (bit == 9) { bit = 0; sh = next_tx(); sda_low = !(sh & 0x80); }
            }
        }
        prev_scl = scl; prev_sda = sda;
    }
} S;

bool other_sda_low = false;   // a second master
bool force_scl_low = false;
int stuck = 0;               // a slave stuck mid-byte: SDA low for this many more SCL pulses
bool prev_scl_t = true;

static void tick() {
    bool scl = !m->scl_oe && !S.scl_low && !force_scl_low;
    bool sda = !m->sda_oe && !S.sda_low && !other_sda_low && !stuck;
    m->scl_i = scl; m->sda_i = sda;
    m->clk = 0; m->eval(); m->clk = 1; m->eval();
    scl = !m->scl_oe && !S.scl_low && !force_scl_low;
    sda = !m->sda_oe && !S.sda_low && !other_sda_low && !stuck;
    S.step(scl, sda);
    if (stuck > 0 && !scl && prev_scl_t) stuck--;    // released after a falling edge
    prev_scl_t = scl;
    cyc++;
}

static uint32_t cmd(int op, int data = 0, int nack = 0) {
    m->cmd = (nack << 11) | (op << 8) | data; m->cmd_v = 1; tick(); m->cmd_v = 0;
    tick(); tick();
    long n = 0;
    while (m->stat & 1) { tick(); if (++n > 10000000) { printf("hang\n"); return 0xFFFFFFFF; } }
    return m->stat;
}
enum { START = 1, STOP = 2, WR = 3, RD = 4, RECOVER = 5 };

static int fails = 0;
static void check(const char* what, bool ok) {
    printf("%-50s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    m = new Vi2c_byte;
    m->rst = 1; for (int i = 0; i < 10; i++) tick(); m->rst = 0; tick();
    check("idle: lines high, magic 0xA5", (m->stat >> 24) == 0xA5 && ((m->stat >> 4) & 3) == 3);

    // mux write, then read back
    uint32_t s;
    cmd(START); s = cmd(WR, 0x75 << 1); bool a1 = !(s & 2);
    s = cmd(WR, 0x04); bool a2 = !(s & 2); cmd(STOP);
    check("mux 0x75 <- 0x04 acked", a1 && a2 && S.mux == 0x04);
    cmd(START); cmd(WR, (0x75 << 1) | 1); s = cmd(RD, 0, 1); cmd(STOP);
    check("mux read back 0x04", ((s >> 8) & 0xFF) == 0x04);

    // INA226-like: pointer 2, repeated start, two bytes
    auto rd16 = [&](int dev, int r) -> int {
        uint32_t t;
        if (cmd(START) & 4) return -1;
        if ((t = cmd(WR, dev << 1)) & 6) return -2;
        if ((t = cmd(WR, r)) & 6) return -3;
        if (cmd(START) & 4) return -4;
        if ((t = cmd(WR, (dev << 1) | 1)) & 6) return -5;
        int hi = (cmd(RD, 0, 0) >> 8) & 0xFF;
        int lo = (cmd(RD, 0, 1) >> 8) & 0xFF;
        cmd(STOP);
        return (hi << 8) | lo;
    };
    check("0x40 reg 2 = 0x02A0", rd16(0x40, 2) == 0x02A0);
    check("0x40 reg 0 = 0x4127", rd16(0x40, 0) == 0x4127);
    // register write: pointer 5, two bytes
    cmd(START); cmd(WR, 0x80); cmd(WR, 5); cmd(WR, 0x12); cmd(WR, 0x34); cmd(STOP);
    check("0x40 reg 5 written 0x1234 and read back", S.reg[5] == 0x1234 && rd16(0x40, 5) == 0x1234);

    // absent device: NACK
    cmd(START); s = cmd(WR, 0x41 << 1); cmd(STOP);
    check("absent 0x41: NACK", (s & 2) != 0);

    // clock stretching after each frame
    S.stretch = 5000;
    check("stretched 5000 cycles: reg 1 = 0x0123", rd16(0x40, 1) == 0x0123);
    S.stretch = 0;

    // another master pulls SDA low while we send a 1 (address bit 6 of 0x75 = 1)
    cmd(START);
    m->cmd = (WR << 8) | (0x75 << 1); m->cmd_v = 1; tick(); m->cmd_v = 0;
    for (int i = 0; i < 40; i++) tick();          // inside the first bit (a 1)
    other_sda_low = true;
    while (m->stat & 1) tick();
    s = m->stat;
    check("arbitration lost on a 1 read as 0", (s & 4) && !m->scl_oe && !m->sda_oe);
    s = cmd(WR, 0x00);
    check("commands ignored until START", (s & 4) && !(s & 1));
    other_sda_low = false;
    for (int i = 0; i < 200; i++) tick();
    S.mode = Slaves::IDLE;
    check("recovers: reg 2 = 0x02A0", rd16(0x40, 2) == 0x02A0);

    // bus held (SDA low) at START: arbitration lost, no transaction
    other_sda_low = true; s = cmd(START); other_sda_low = false;
    check("START with SDA low: arbitration lost", (s & 4) != 0);
    for (int i = 0; i < 200; i++) tick();
    check("then works: reg 0 = 0x4127", rd16(0x40, 0) == 0x4127);

    // SCL held low beyond TMO
    cmd(START); cmd(WR, 0x80);
    force_scl_low = true; s = cmd(WR, 0x02); force_scl_low = false;
    check("SCL held low: timeout", (s & 8) && !m->scl_oe && !m->sda_oe);
    for (int i = 0; i < 200; i++) tick();
    S.mode = Slaves::IDLE;
    check("then works: reg 2 = 0x02A0", rd16(0x40, 2) == 0x02A0);

    // a slave left driving SDA low (master gave up mid-byte): START fails,
    // RECOVER clocks it free and ends with a STOP
    stuck = 5; S.mode = Slaves::IDLE;
    s = cmd(START);
    check("stuck SDA: START loses arbitration", (s & 4) != 0);
    int st0 = S.stops;
    s = cmd(RECOVER);
    check("RECOVER frees SDA after 5 pulses, ends in STOP",
          !(s & 0xE) && stuck == 0 && S.stops == st0 + 1 && ((s >> 4) & 3) == 3);
    check("then works: reg 2 = 0x02A0", rd16(0x40, 2) == 0x02A0);
    stuck = 9; S.mode = Slaves::IDLE;
    s = cmd(RECOVER);
    check("RECOVER with 9 stuck pulses: frees it", !(s & 0xE) && stuck == 0);
    stuck = 20;
    s = cmd(RECOVER);
    check("RECOVER with SDA held for good: arbitration lost", (s & 4) && !m->scl_oe && !m->sda_oe);
    stuck = 0; for (int i = 0; i < 200; i++) tick(); S.mode = Slaves::IDLE;
    s = cmd(RECOVER);
    check("RECOVER on an idle bus: STOP, no error", !(s & 0xE) && ((s >> 4) & 3) == 3);
    check("then works: reg 0 = 0x4127", rd16(0x40, 0) == 0x4127);

    printf("%llu cycles, %d starts, %d stops\n", (unsigned long long)cyc, S.starts, S.stops);
    printf(fails ? "FAIL\n" : "PASS\n");
    delete m;
    return fails ? 1 : 0;
}
