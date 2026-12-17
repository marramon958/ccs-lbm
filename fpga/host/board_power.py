#!/usr/bin/env python3
"""Board power of the VCU128 through its I2C.

The bitstream has two byte-level I2C masters (rtl/i2c_byte.sv) at 0x0E8
(IIC0_MAIN) and 0x0EC (IIC1_MAIN); this module builds the transactions.
UG1302 puts behind the PCA9544A switch at 0x75: channel 0, the INA226
monitors of the FPGA rails; channel 2, the Intersil PMBus regulators. The
bus is shared with the board's system controller: a transaction that loses
arbitration or finds the switch on another channel is retried.

    board_power.py --scan  [--serial DEV | --tcp HOST:PORT] [--mhz F]
    board_power.py --watch SECONDS [--serial ...]

Used by lbm_board.py --power (sampling during a run).
"""
import sys
import time

START, STOP, WR, RD, RECOVER = 1, 2, 3, 4, 5
MUX = 0x75
I2C_REG = (0x0E8, 0x0EC)


class I2CError(Exception):
    pass


class Retry(Exception):
    pass


class I2C:
    def __init__(self, board, bus=0):
        self.b, self.reg = board, I2C_REG[bus]
        self.retries = 0
        self.recovers = 0

    def present(self):
        return self.b.rd(self.reg) >> 24 == 0xA5

    def op(self, code, data=0, nack=0):
        self.b.wr(self.reg, nack << 11 | code << 8 | data)
        for _ in range(1000):
            s = self.b.rd(self.reg)
            if not s & 1:
                break
        else:
            raise I2CError("engine stuck busy")
        if s & 4:
            raise Retry("arbitration lost")
        if s & 8:
            raise I2CError("SCL held low (timeout)")
        return s

    def sda_low(self):
        return not self.b.rd(self.reg) >> 5 & 1

    def recover(self):
        """bus clear: up to 9 SCL pulses until a slave stuck mid-byte lets SDA
        go, then STOP; True when the bus is free"""
        self.recovers += 1
        self.b.wr(self.reg, RECOVER << 8)
        for _ in range(1000):
            s = self.b.rd(self.reg)
            if not s & 1:
                break
        return not s & 0xC and s >> 4 & 3 == 3

    def stop(self):
        try:
            self.op(STOP)
        except Retry:
            pass

    def _write(self, addr, data):
        self.op(START)
        if self.op(WR, addr << 1) & 2:
            self.stop()
            return False
        for x in data:
            if self.op(WR, x) & 2:
                self.stop()
                return False
        self.stop()
        return True

    def _read(self, addr, cmd, n):
        """write cmd bytes, repeated START, read n bytes; None on NACK"""
        self.op(START)
        if cmd:                     # write the command bytes, then repeated START
            if self.op(WR, addr << 1) & 2:
                self.stop()
                return None
            for x in cmd:
                if self.op(WR, x) & 2:
                    self.stop()
                    return None
            self.op(START)
        if self.op(WR, addr << 1 | 1) & 2:
            self.stop()
            return None
        out = [self.op(RD, 0, int(i == n - 1)) >> 8 & 0xFF for i in range(n)]
        self.stop()
        return out

    def _retry(self, f, *a):
        for _ in range(20):
            try:
                return f(*a)
            except Retry:
                self.retries += 1
                time.sleep(0.002)
                if self.sda_low():          # still held: someone stuck mid-byte
                    time.sleep(0.01)
                    if self.sda_low():
                        self.recover()
        raise I2CError("arbitration lost 20 times")

    def write(self, addr, data):
        return self._retry(self._write, addr, data)

    def read(self, addr, cmd, n):
        return self._retry(self._read, addr, cmd, n)

    # PCA9544A: control byte 0x04 | channel; the channel is checked before and
    # after each access, in case the system controller moved it
    def on_channel(self, ch, f, *a):
        want = 0x04 | ch
        for _ in range(20):
            if not self.write(MUX, [want]):
                raise I2CError("no switch at 0x75")
            c = self.read(MUX, [], 1)
            if c is None or c[0] & 7 != want:
                self.retries += 1
                continue
            r = f(*a)
            c = self.read(MUX, [], 1)
            if c is not None and c[0] & 7 == want:
                return r
            self.retries += 1
        raise I2CError("switch channel kept changing")


def lin11(v):
    """PMBus LINEAR11"""
    e = v >> 11
    e = e - 32 if e & 0x10 else e
    m = v & 0x7FF
    m = m - 2048 if m & 0x400 else m
    return m * 2.0 ** e


def lin16(v, mode):
    e = mode & 0x1F
    e = e - 32 if e & 0x10 else e
    return v * 2.0 ** e


# INA226: 0x01 shunt voltage (2.5 uV/LSB, signed), 0x02 bus voltage (1.25 mV/LSB),
# 0x05 calibration, 0xFE manufacturer (0x5449 "TI"), 0xFF die id (0x2260)
INA_REGS = {0x00: "config", 0x01: "shunt", 0x02: "bus", 0x03: "power", 0x04: "current",
            0x05: "cal", 0xFE: "manuf", 0xFF: "die"}
# PMBus reads (word unless noted)
PMB = {0x88: "READ_VIN", 0x89: "READ_IIN", 0x8B: "READ_VOUT", 0x8C: "READ_IOUT",
       0x8D: "READ_TEMP1", 0x96: "READ_POUT", 0x97: "READ_PIN"}


def ina_word(i2c, a, r):
    v = i2c.read(a, [r], 2)
    return None if v is None else v[0] << 8 | v[1]


def pmb_word(i2c, a, page, r):
    if page is not None and not i2c.write(a, [0x00, page]):
        return None
    v = i2c.read(a, [r], 2)
    return None if v is None else v[1] << 8 | v[0]


def pmb_byte(i2c, a, page, r):
    if page is not None and not i2c.write(a, [0x00, page]):
        return None
    v = i2c.read(a, [r], 1)
    return None if v is None else v[0]


def scan(i2c):
    """devices answering on each switch channel, then what they report"""
    found = {}
    for ch in range(4):
        def probe():
            return [a for a in range(0x08, 0x78) if a != MUX and i2c.write(a, [])]
        try:
            found[ch] = i2c.on_channel(ch, probe)
        except I2CError as e:
            print(f"channel {ch}: {e}")
            continue
        print(f"channel {ch}: " + " ".join(f"0x{a:02x}" for a in found[ch]))
    for ch, devs in found.items():
        for a in devs:
            if 0x40 <= a <= 0x4F:
                regs = i2c.on_channel(ch, lambda: {n: ina_word(i2c, a, r) for r, n in INA_REGS.items()})
                print(f"  ch{ch} 0x{a:02x} INA226? " + " ".join(
                    f"{n}={v:04x}" if v is not None else f"{n}=-" for n, v in regs.items()))
            elif 0x60 <= a <= 0x6F:
                def pm():
                    out = {}
                    for page in (0, 1, 2, 3):
                        mode = pmb_byte(i2c, a, page, 0x20)
                        if mode is None:
                            break
                        vals = {n: pmb_word(i2c, a, None, r) for r, n in PMB.items()}
                        out[page] = (mode, vals)
                    return out
                res = i2c.on_channel(ch, pm)
                for page, (mode, vals) in res.items():
                    txt = []
                    for n, v in vals.items():
                        if v is None:
                            txt.append(f"{n}=-")
                        elif n == "READ_VOUT":
                            txt.append(f"{n}={lin16(v, mode):.4f}")
                        else:
                            txt.append(f"{n}={lin11(v):.3f}")
                    print(f"  ch{ch} 0x{a:02x} page {page} VOUT_MODE={mode:02x} " + " ".join(txt))
    print(f"retries: {i2c.retries}, bus clears: {i2c.recovers}")


# UG1302 "Onboard Power System Devices": PMBus regulators behind channel 2
REGULATORS = {0x60: "U22 SYS_1V8/MGTVCCAUX/MGTAVCC", 0x61: "U68 UTIL_1V35/SYS_1V0",
              0x62: "U44 QDR4_VDDQ/UTIL_1V30", 0x63: "U15 VCC1V8/VADJ",
              0x64: "U67 RLD3_VDDQ/DDR4_VDDQ", 0x65: "U31 VCCINT/VCCBRAM",
              0x68: "U36 VCCHBM", 0x69: "U24 MGTAVTT", 0x6A: "U3 UTIL_3V3",
              0x6B: "U12 UTIL_5V0"}


# What the VCU128 answers on channel 2 (measured):
#   0x65 (U31, Renesas): PAGE 0/1, DIRECT format - VOUT mV, IOUT 0.1 A,
#        VIN mV, IIN 10 mA (input of both rails together)
#   0x68-0x6B: one rail each, no PAGE, LINEAR11 (VOUT LINEAR16), PEC after
#        each word
#   0x61-0x64 (ISL91302B) do not answer as PMBus: byte registers, read with
#        ISL_* below; 0x60 (ISL91211) has another map: not used
RAILS = [(0x65, 1, "VCCINT", "direct"), (0x65, 0, "VCCBRAM", "direct"),
         (0x68, None, "VCCHBM", "linear"), (0x69, None, "MGTAVTT", "linear"),
         (0x6A, None, "UTIL_3V3", "linear"), (0x6B, None, "UTIL_5V0", "linear")]


# ISL91302B (FN8828 §5.4, Table 8): ADC telemetry at 0x16-0x33, 16-bit
# big-endian S13.2 (LSB 0.25 mV / 0.25 mA / 0.25 C), except the total buck
# current (0x20, 0x2A) whose LSB is 1 mA. Plain I2C register reads with
# auto-increment. Buck 1 and buck 2 are the two outputs of the device (UG1302:
# PH_A/B/D and PH_C on U67). The devices run from PVIN = 5 V, so their power
# is already part of UTIL_5V0: these rails are reported but not added to
# the totals.
ISL_RAILS = [(0x64, 2, "DDR4_VDDQ"), (0x64, 1, "RLD3_VDDQ"),
             (0x63, 1, "VCC1V8"), (0x63, 2, "VADJ"),
             (0x62, 1, "QDR4_VDDQ"), (0x62, 2, "UTIL_1V30"),
             (0x61, 1, "UTIL_1V35"), (0x61, 2, "SYS_1V0")]


def isl_read(i2c, a):
    """(vout1 V, iout1 A, vout2 V, iout2 A, temp C) of an ISL91302B"""
    r = i2c.read(a, [0x16], 26)
    if r is None:
        return None

    def s16(k):
        v = r[k] << 8 | r[k + 1]
        return v - 65536 if v & 0x8000 else v
    return (s16(0x24 - 0x16) / 4000, s16(0x20 - 0x16) / 1000,
            s16(0x2E - 0x16) / 4000, s16(0x2A - 0x16) / 1000, s16(0) / 4)


class PowerSampler:
    """Output power of each rail in RAILS (VOUT * IOUT) and the regulators'
    input power (12 V side): FPGA core and BRAM, HBM, transceiver
    termination and the board's 3.3 V / 5 V utility rails. The ISL91302B
    outputs (ISL_RAILS, among them the DDR4) are sampled too, reported per
    rail, and left out of the sums (they are fed from UTIL_5V0)."""

    def __init__(self, i2c, ch=2):
        self.i2c, self.ch = i2c, ch
        self.rails = []

        def discover():
            for a, page, name, fmt in RAILS:
                if (page is None or i2c.write(a, [0x00, page])) and pmb_word(i2c, a, None, 0x8B) is not None:
                    self.rails.append((a, page, name, fmt))
        i2c.on_channel(ch, discover)
        self.isl = []

        def discover_isl():
            for a in sorted({a for a, _, _ in ISL_RAILS}):
                if isl_read(i2c, a) is not None:
                    self.isl.append(a)
        i2c.on_channel(ch, discover_isl)
        self.modes = {}

        def modes():
            for a, page, name, fmt in self.rails:
                if fmt == "linear":
                    self.modes[a] = pmb_byte(i2c, a, None, 0x20)
        i2c.on_channel(ch, modes)

    def _rail(self, a, page, fmt):
        i2c = self.i2c
        if page is not None:
            i2c.write(a, [0x00, page])
        vo, io = pmb_word(i2c, a, None, 0x8B), pmb_word(i2c, a, None, 0x8C)
        if fmt == "direct":
            pout = vo / 1000 * io / 10
            vi, ii = pmb_word(i2c, a, None, 0x88), pmb_word(i2c, a, None, 0x89)
            pin = vi / 1000 * ii / 100 if page == 0 else 0.0   # once per device
        else:
            pout = lin16(vo, self.modes[a]) * lin11(io)
            pin = lin11(pmb_word(i2c, a, None, 0x97))
        return pout, pin

    def sample(self):
        def rd():
            return ({name: self._rail(a, page, fmt) for a, page, name, fmt in self.rails},
                    {a: isl_read(self.i2c, a) for a in self.isl})
        r, isl = self.i2c.on_channel(self.ch, rd)
        po = {n: v[0] for n, v in r.items()}
        pi = {n: v[1] for n, v in r.items()}
        tot_o, tot_i = sum(po.values()), sum(pi.values())
        for a, out, name in ISL_RAILS:
            t = isl.get(a)
            if t is not None:
                po[name] = t[0] * t[1] if out == 1 else t[2] * t[3]
        return time.time(), tot_o, tot_i, po, pi

    def describe(self):
        return ("rails: " + " ".join(f"{n}(0x{a:02x}{'' if p is None else '/' + str(p)})"
                                     for a, p, n, _ in self.rails) +
                "; within UTIL_5V0: " + " ".join(f"{n}(0x{a:02x}/buck{o})"
                                                 for a, o, n in ISL_RAILS if a in self.isl))


def main():
    import argparse
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from lbm_board import Link, Board
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", default="/dev/serial/by-id/usb-Xilinx_VCU128_682246154292-if01-port0")
    ap.add_argument("--tcp")
    ap.add_argument("--mhz", type=float, default=240)
    ap.add_argument("--bus", type=int, default=0)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--watch", type=float, metavar="SECONDS", help="sample the power for SECONDS")
    a = ap.parse_args()
    link = Link(serial_dev=None if a.tcp else a.serial, tcp=a.tcp)
    b = Board(link, a.mhz * 1e6)
    b.resync()
    i2c = I2C(b, a.bus)
    if not i2c.present():
        sys.exit("no I2C engine in this bitstream")
    s = b.rd(I2C_REG[a.bus])
    print(f"bus {a.bus}: SCL={s >> 4 & 1} SDA={s >> 5 & 1}")
    if i2c.sda_low():
        print("SDA held low: bus clear " + ("ok" if i2c.recover() else "FAILED"))
    if a.scan:
        scan(i2c)
    if a.watch:
        ps = PowerSampler(i2c)
        print(ps.describe())
        t0 = time.time()
        while time.time() - t0 < a.watch:
            t, po, pi, d, _ = ps.sample()
            print(f"{t - t0:7.2f} s  out {po:7.2f} W  in {pi:7.2f} W  " +
                  " ".join(f"{n}:{v:.2f}" for n, v in d.items()))
        print(f"retries: {i2c.retries}")


if __name__ == "__main__":
    main()
