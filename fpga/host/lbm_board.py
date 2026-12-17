#!/usr/bin/env python3
"""Host program of the LBM accelerator (synth/vcu128/uart_host.sv protocol).

Loads a case exported by the reference model (LBM_EXPORT=DIR: init.bin,
consts.txt, final.bin), splits it in slabs as tb/tb_top.cpp does, writes the
registers, runs the steps, reads the result back and compares it with
final.bin to the bit. A buffer is split in NL = record bytes / 32 lanes,
one pseudo-channel each: beat j of every record in lane j (rtl/lbm_cu.sv). Talks to the board over its USB UART or to the board
testbench (tb/tb_board.cpp) over TCP.

    lbm_board.py DIR [--serial DEV | --tcp HOST:PORT] [--baud B] [--mhz F]
                     [--steps N] [--no-check]
    lbm_board.py --info [--serial DEV | --tcp HOST:PORT]

--steps N runs N steps instead of the exported count (no comparison then):
for timing and power runs.

--power samples the board's regulators over PMBus (host/board_power.py,
bitstreams with the I2C engine): for --idle seconds before the start, then
all through the run; prints the mean power and the energy per update.

Tile reference (consts.txt "ref"): the
bitstream must have INFO bit 26 (REF). REFC gets the mode and the period K,
tables 1-2 of sig.bin (sigma_dec, sigma_enc of the start image) go to the
units through SIG_SEL / SIG_DATA, and after the run both tables are read
back and compared with tables 3-4. A REF bitstream with an image without
the reference runs with mode 0 (sigma = 0).
"""
import argparse
import os
import socket
import struct
import sys
import time

PCSZ = 1 << 28          # 256 MB per HBM pseudo-channel
LINE = 32
CHUNK = 2048            # lines per 'P'/'G' command


class Link:
    """Byte stream to the FPGA: pyserial port or TCP socket."""

    def __init__(self, serial_dev=None, tcp=None, baud=6_000_000):
        self.ser = self.sock = None
        if tcp:
            host, port = tcp.rsplit(":", 1)
            for _ in range(100):
                try:
                    self.sock = socket.create_connection((host, int(port)))
                    break
                except OSError:
                    time.sleep(0.1)
            if not self.sock:
                sys.exit(f"cannot connect to {tcp}")
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.settimeout(3600)   # the testbench is slow
        else:
            import serial
            self.ser = serial.Serial(serial_dev, baud, timeout=2)

    def send(self, b):
        if self.sock:
            self.sock.sendall(b)
        else:
            self.ser.write(b)

    def recv(self, n):
        out = bytearray()
        while len(out) < n:
            if self.sock:
                c = self.sock.recv(min(n - len(out), 1 << 20))
            else:
                c = self.ser.read(n - len(out))
            if not c:
                raise TimeoutError(f"timeout: got {len(out)} of {n} bytes")
            out += c
        return bytes(out)

    def flush_in(self):
        if self.ser:
            time.sleep(0.05)
            self.ser.reset_input_buffer()

    def set_baud(self, baud):
        if self.ser:
            self.ser.baudrate = baud


class Board:
    def __init__(self, link, clk_hz=300e6):
        self.l = link
        self.clk = clk_hz
        self.retries = 0       # chunks read again after bytes were lost

    # ---- protocol
    def sync(self):
        """Waits for every HBM write; returns (hbm_ready, err, rx_overrun)."""
        self.l.send(b"S")
        r = self.l.recv(2)
        if r[0] != 0x4C:
            raise IOError(f"bad sync answer {r.hex()}")
        return bool(r[1] & 1), bool(r[1] & 2), bool(r[1] & 4)

    def resync(self):
        """After a broken command: the FPGA drops it after its timeout. The
        UART keeps the rate of the last 'B' until the FPGA is reprogrammed,
        so over a serial port every rate this program sets is tried."""
        rates = [None] if not self.l.ser else [6e6, 12e6, 3e6, 4e6, 10e6]
        for r in rates:
            if r:
                self.l.set_baud(self.clk / round(self.clk / r))
            time.sleep(0.2)
            self.l.flush_in()
            try:
                return self.sync()
            except (TimeoutError, IOError):
                continue
        raise IOError("no answer from the FPGA at any rate")

    def wr(self, a, d):
        self.l.send(b"W" + struct.pack("<HI", a, d & 0xFFFFFFFF))

    def rd(self, a):
        self.l.send(b"R" + struct.pack("<H", a))
        return struct.unpack("<I", self.l.recv(4))[0]

    def w64(self, a, v):
        self.wr(a, v & 0xFFFFFFFF)
        self.wr(a + 4, v >> 32)

    def put(self, addr, data):
        assert addr % LINE == 0 and len(data) % LINE == 0
        for o in range(0, len(data), CHUNK * LINE):
            part = data[o:o + CHUNK * LINE]
            n = len(part) // LINE
            self.l.send(b"P" + (addr + o).to_bytes(5, "little") + struct.pack("<I", n) + part)
        ok, err, ovr = self.sync()
        if err or ovr:
            raise IOError(f"HBM write: err={err} rx_overrun={ovr}")

    def get(self, addr, nbytes):
        assert addr % LINE == 0 and nbytes % LINE == 0
        out = bytearray()
        for o in range(0, nbytes, CHUNK * LINE):
            n = min(CHUNK, (nbytes - o) // LINE)
            for tries in range(4):
                self.l.send(b"G" + (addr + o).to_bytes(5, "little") + struct.pack("<I", n))
                try:
                    out += self.l.recv(n * LINE)
                    break
                except TimeoutError as e:
                    # bytes lost on the way to the PC (the USB UART's own
                    # buffer overruns): the
                    # FPGA has sent the whole chunk, so drain, sync, ask again
                    if tries == 3:
                        raise
                    self.retries += 1
                    print(f"link: {e} at {addr + o:#x}, chunk read again", flush=True)
                    time.sleep(0.2)
                    self.l.flush_in()
                    self.sync()
        ok, err, ovr = self.sync()
        if err:
            raise IOError("HBM read: error response")
        return bytes(out)

    def baud(self, new_baud):
        if not self.l.ser:
            return
        div = round(self.clk / new_baud)
        self.l.send(b"B" + struct.pack("<H", div))
        if self.l.recv(1) != b"b":
            raise IOError("no answer to the baud change")
        time.sleep(0.01)
        self.l.set_baud(self.clk / div)
        self.l.flush_in()
        self.sync()

    def info(self):
        v = self.rd(0x03C)
        # NCU, Q, D, and MX (bit 0), PACK (bit 1), REF (bit 2)
        return v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF

    # ---- tile reference (lbm_top: SIG_SEL 0x0F8, SIG_DATA 0x0FC)
    def sig_load(self, tables, ntx, nty):
        """tables[0] = sigma_dec, tables[1] = sigma_enc: 9 ints per tile,
        tile (tx, ty) at ty * ntx + tx. Resets the roles of the banks first."""
        first = True
        for tab in range(2):
            for ty in range(nty):
                cmd = bytearray()
                for tx in range(ntx):
                    sel = (1 << 31 if first else 0) | tab << 28 | ty << 12 | tx
                    first = False
                    cmd += b"W" + struct.pack("<HI", 0x0F8, sel)
                    for v in tables[tab][9 * (ty * ntx + tx):9 * (ty * ntx + tx) + 9]:
                        cmd += b"W" + struct.pack("<HI", 0x0FC, v & 0xFFFFF)
                self.l.send(bytes(cmd))
                ok, err, ovr = self.sync()
                if ovr:
                    raise IOError("sigma tables: rx_overrun")

    def sig_read(self, ntx, nty):
        """The two tables (sigma_dec, sigma_enc) after a run, as sig_load
        takes them. A tile is a SIG_SEL write and nine SIG_DATA reads; up to
        24 tiles go in one batch (the FPGA's RX FIFO holds 1 KB)."""
        out = [[], []]
        for tab in range(2):
            for ty in range(nty):
                for t0 in range(0, ntx, 24):
                    tiles = range(t0, min(ntx, t0 + 24))
                    cmd = bytearray()
                    for tx in tiles:
                        cmd += b"W" + struct.pack("<HI", 0x0F8, tab << 28 | ty << 12 | tx)
                        cmd += (b"R" + struct.pack("<H", 0x0FC)) * 9
                    for tries in range(4):
                        self.l.send(bytes(cmd))
                        try:
                            r = self.l.recv(36 * len(tiles))
                            break
                        except TimeoutError as e:      # as in get()
                            if tries == 3:
                                raise
                            self.retries += 1
                            print(f"link: {e} in the sigma tables, batch read again", flush=True)
                            time.sleep(0.2)
                            self.l.flush_in()
                            self.sync()
                    out[tab] += list(struct.unpack(f"<{9 * len(tiles)}i", r))
        return out


def load_case(d):
    k = {}
    for line in open(f"{d}/consts.txt"):
        f = line.split()
        if len(f) >= 2:
            k[f[0]] = int(f[1], 0)
    init = open(f"{d}/init.bin", "rb").read()
    fin = open(f"{d}/final.bin", "rb").read()
    if k.get("pack"):   # packed rows: the beats used by each row
        k["init_len"] = [int(x) for x in open(f"{d}/init.bin.len")]
        k["final_len"] = [int(x) for x in open(f"{d}/final.bin.len")]
    return k, init, fin


def split(data, rby, nl):
    """Records of rby bytes -> nl lanes of 32-byte beats."""
    return [b"".join(data[r + 32 * j:r + 32 * j + 32] for r in range(0, len(data), rby))
            for j in range(nl)]


def join(lanes, rby):
    out = bytearray(len(lanes[0]) * len(lanes))
    for j, ln in enumerate(lanes):
        for c in range(len(ln) // 32):
            out[c * rby + 32 * j:c * rby + 32 * j + 32] = ln[32 * c:32 * c + 32]
    return bytes(out)


def slab_rows(L, ncu, tile=1):
    """Rows of each unit's slab, as tb/tb_top.cpp splits them. With the tile
    reference the boundaries fall on
    multiples of tile rows: the ceil(L / tile) rows of tiles are split as
    evenly as possible and only the top slab may end in a partial row of
    tiles. tile = 1 is the split without it."""
    nt = -(-L // tile)
    nloc, acc = [], 0
    for i in range(ncu):
        n = min((nt // ncu + (1 if i < nt % ncu else 0)) * tile, L - acc)
        if tile > 1 and n <= 0:
            sys.exit(f"{nt} rows of tiles for {ncu} units")
        nloc.append(n)
        acc += n
    return nloc


def run_case(b, d, steps=None, check=True, power=None, idle=5.0):
    k, init, fin = load_case(d)
    nx, ny, nz, rw, q = k["nx"], k["ny"], k["nz"], k["record_words"], k["Q"]
    d3 = nz > 1 or q == 19
    ncu, hq, hd, hmx = b.info()
    if hq != q:
        sys.exit(f"the bitstream is for Q={hq}, the case has Q={q}")
    pack = k.get("pack", 0)
    if hmx & 1 != k.get("mx", 0):
        sys.exit(f"the bitstream has MX={hmx & 1}, the case has mx={k.get('mx', 0)}")
    if hmx >> 1 & 1 != pack:
        sys.exit(f"the bitstream has PACK={hmx >> 1 & 1}, the case has pack={pack}")
    ref = k.get("ref", 0)
    if ref and not hmx >> 2 & 1:
        sys.exit(f"the case has the tile reference (ref={ref}), the bitstream has REF=0")
    if ref and k["ref_tile"] != 4:
        sys.exit(f"ref_tile {k['ref_tile']}: the bitstream has B = 4")
    rby = rw * 4
    nl = rby // LINE
    L = nz if d3 else ny
    if pack:     # a region of row_beats beats per row, one lane
        rby, nl = LINE, 1
        R = U = k["row_beats"] * LINE
        total = ny * U
    else:
        total = nx * ny * nz * rby
        R = nx * (ny if d3 else 1) * rby     # bytes of a row/plane
        U = R // nl                          # the same in one lane
    assert len(init) == total and len(fin) == total
    nloc = slab_rows(L, ncu, k["ref_tile"] if k.get("ref") else 1)
    o = [sum(nloc[:i]) for i in range(ncu)]
    # debugging (DDR4 back-end only, where any port reaches all of memory): move every buffer
    off = int(os.environ.get("LBM_BOARD_OFFSET", "0"), 0)
    A = [2 * nl * i * PCSZ + off for i in range(ncu)]
    B = [A[i] + nl * PCSZ for i in range(ncu)]
    nsteps = k["steps"] if steps is None else steps

    t0 = time.time()
    for i in range(ncu):
        for j, ln in enumerate(split(init[o[i] * R:(o[i] + nloc[i]) * R], rby, nl)):
            b.put(A[i] + j * PCSZ, ln)
    t_up = time.time() - t0

    b.wr(0x010, nsteps); b.wr(0x014, nx); b.wr(0x018, ny)
    b.wr(0x01C, k["omega"]); b.wr(0x020, k["cs"])
    for j in range(3):
        b.wr(0x024 + 4 * j, k[f"halfF{j}"])
        b.wr(0x030 + 4 * j, k[f"F{j}"])
    for j in range(q):
        b.wr(0x040 + 4 * j, k[f"cF{j}"])
    for i in range(ncu):
        km, kp = (i - 1) % ncu, (i + 1) % ncu
        r = 0x100 + 0x40 * i
        b.wr(r, nloc[i])
        b.w64(r + 0x08, A[i]); b.w64(r + 0x10, B[i])
        b.w64(r + 0x18, A[km] + (nloc[km] - 1) * U); b.w64(r + 0x20, A[kp])
        b.w64(r + 0x28, B[km] + (nloc[km] - 1) * U); b.w64(r + 0x30, B[kp])
        b.wr(r + 0x38, o[i] * nx * (ny if d3 else 1))     # mx: first cell of the slab
    if k.get("mx"):     # storage mx (model/lbmref.c sim_step_mx)
        b.wr(0x0A0, k["E"]); b.wr(0x0A4, k["step0"])
        b.w64(0x0A8, k["Fx18"] & (1 << 64) - 1); b.w64(0x0B0, k["Fy18"] & (1 << 64) - 1)
        for j in range(9):
            b.wr(0x0C0 + 4 * j, k[f"mwk1_{j}"])
    if pack:     # row lengths of the initial image (buffer A), after NLOC
        for i in range(ncu):
            for r in range(nloc[i]):
                b.wr(0x0F0, i << 24 | r)
                b.wr(0x0F4, k["init_len"][o[i] + r])
    sig = None
    if ref:      # tile reference: mode, period, the tables of the start image (after NLOC)
        ntx, nty = k["ref_tiles_x"], k["ref_tiles_y"]
        raw = open(f"{d}/sig.bin", "rb").read()
        nt = ntx * nty
        if len(raw) != 4 * 9 * 4 * nt:
            sys.exit("sig.bin: wrong size")
        sig = [list(struct.unpack_from(f"<{9 * nt}i", raw, 36 * nt * j)) for j in range(4)]
        b.wr(0x0B8, (k["ref_every"] & 15) | (ref & 3) << 8)
        b.sig_load(sig[:2], ntx, nty)
    elif hmx >> 2 & 1:
        b.wr(0x0B8, 4)     # mode 0: sigma = 0
    idle_s, run_s = [], []
    if power:
        t0 = time.time()
        while time.time() - t0 < idle:
            idle_s.append(power.sample())
    b.wr(0x000, 1)
    t1 = time.time()
    while not b.rd(0x004) & 2:
        if power:
            run_s.append(power.sample())
        else:
            time.sleep(0.01)
    if k.get("mx") and b.rd(0x004) & 4:
        print("encoder error flag set")
        bad_enc = True
    else:
        bad_enc = False
    if ref and b.rd(0x004) & 8:
        print("tile reference error flag set")
        bad_enc = True
    t_run = time.time() - t1
    cyc = b.rd(0x008) | (b.rd(0x00C) << 32)
    rbeats = b.rd(0x090) | (b.rd(0x094) << 32)     # HBM beats of the run, all ports
    wbeats = b.rd(0x098) | (b.rd(0x09C) << 32)
    cells = nx * ny * nz
    mlups = cells * nsteps / (cyc / b.clk) / 1e6
    res = None
    bad = 0
    t_down = 0.0
    if check and steps is None and pack:
        t2 = time.time()
        fb = nsteps % 2
        res = bytearray(total)
        for i in range(ncu):
            base = B[i] if fb else A[i]
            img = b.get(base, nloc[i] * U)
            for r in range(nloc[i]):
                y = o[i] + r
                b.wr(0x0F0, i << 24 | fb << 16 | r)
                ln = b.rd(0x0F4)
                if ln != k["final_len"][y]:
                    if bad < 10:
                        print(f"MISMATCH row {y}: length fpga {ln} model {k['final_len'][y]}")
                    bad += 1
                    continue
                res[y * U:y * U + ln * LINE] = img[r * U:r * U + ln * LINE]
        t_down = time.time() - t2
        if os.environ.get("LBM_BOARD_DUMP"):   # debugging: the rows read back, as final.bin
            with open(os.environ["LBM_BOARD_DUMP"], "wb") as f:
                f.write(res)
        x = struct.unpack(f"<{total // 4}I", res)
        y = struct.unpack(f"<{total // 4}I", fin)
        for w in range(total // 4):
            if x[w] != y[w]:
                if bad < 10:
                    print(f"MISMATCH row {w * 4 // U} beat {w * 4 % U // LINE} word {w % 8}: "
                          f"fpga {x[w]:08x} model {y[w]:08x}")
                bad += 1
        if ref:      # both final tables against tables 3-4 of sig.bin
            got = b.sig_read(ntx, nty)
            for tab, name in ((0, "dec"), (1, "enc")):
                nb = 0
                for j, (u, v) in enumerate(zip(got[tab], sig[2 + tab])):
                    if u != v:
                        if nb < 10:
                            print(f"MISMATCH sigma_{name} tile ({j // 9 % ntx},{j // 9 // ntx}) q {j % 9}: "
                                  f"fpga {u} model {v}")
                        nb += 1
                print(f"tile reference: sigma_{name} {nb} values differ")
                bad += nb
    elif check and steps is None:
        t2 = time.time()
        res = bytearray()
        for i in range(ncu):
            base = B[i] if nsteps % 2 else A[i]
            res += join([b.get(base + j * PCSZ, nloc[i] * U) for j in range(nl)], rby)
        t_down = time.time() - t2
        words = total // 4
        x = struct.unpack(f"<{words}I", res)
        y = struct.unpack(f"<{words}I", fin)
        for w in range(words):
            if x[w] != y[w]:
                if bad < 10:
                    c = w // rw
                    print(f"MISMATCH cell ({c % nx},{c // nx % ny},{c // nx // ny}) word {w % rw}: "
                          f"fpga {x[w]:08x} model {y[w]:08x}")
                bad += 1
    cpc = cyc / (nsteps * cells)
    print(f"{d}: {nx}x{ny}x{nz}, {ncu} units, {nsteps} steps, {cyc} cycles "
          f"({cpc:.3f} cycles/cell/step, {cpc * ncu:.3f} per unit), {mlups:.1f} MLUPS at "
          f"{b.clk / 1e6:.0f} MHz; HBM read {rbeats} write {wbeats} beats "
          f"({(rbeats + wbeats) * LINE / (nsteps * cells):.2f} bytes per update); load {t_up:.1f} s, run {t_run:.2f} s, read {t_down:.1f} s"
          + (f"; {bad} words differ" if res is not None else "")
          + (f"; {b.retries} chunks read again" if b.retries else ""))
    if power:
        def mean(v, k):
            return sum(x[k] for x in v) / len(v) if v else float("nan")
        t_c = cyc / b.clk
        e = mean(run_s, 1) * t_c / (cells * nsteps) * 1e9
        e_in = mean(run_s, 2) * t_c / (cells * nsteps) * 1e9
        print(f"power (regulator outputs): idle {mean(idle_s, 1):.2f} W ({len(idle_s)} samples), "
              f"run {mean(run_s, 1):.2f} W ({len(run_s)} samples), {e:.2f} nJ per update "
              f"({(mean(run_s, 1) - mean(idle_s, 1)) * t_c / (cells * nsteps) * 1e9:.2f} above idle); "
              f"regulator inputs: idle {mean(idle_s, 2):.2f} W, run {mean(run_s, 2):.2f} W, {e_in:.2f} nJ per update")
        if os.environ.get("LBM_POWER_TRACE"):   # every sample: time, totals, rails
            with open(os.environ["LBM_POWER_TRACE"], "w") as f:
                names = list((idle_s or run_s)[0][3])
                f.write("phase,t,out,in," + ",".join(names) + "\n")
                for lab, v in (("idle", idle_s), ("run", run_s)):
                    for x in v:
                        f.write(f"{lab},{x[0]:.3f},{x[1]:.3f},{x[2]:.3f}," +
                                ",".join(f"{x[3][n]:.4f}" for n in names) + "\n")
        for lab, v in (("idle", idle_s), ("run", run_s)):
            if v:
                print(f"  rails, {lab} mean W: " + " ".join(
                    f"{n} {sum(x[3][n] for x in v) / len(v):.2f}" for n in v[0][3]))
    if res is not None:
        print("PASS" if bad == 0 and not bad_enc else "FAIL")
    return bad == 0 and not bad_enc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--serial", default="/dev/serial/by-id/usb-Xilinx_VCU128_682246154292-if01-port0")
    ap.add_argument("--tcp")
    ap.add_argument("--baud", type=float, default=6e6, help="rate after connecting (12e6 = FT4232 maximum)")
    ap.add_argument("--mhz", type=float, default=300)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--power", action="store_true", help="sample board power over PMBus during the run")
    ap.add_argument("--idle", type=float, default=5.0, help="seconds of idle power before the start")
    a = ap.parse_args()
    link = Link(serial_dev=None if a.tcp else a.serial, tcp=a.tcp)
    b = Board(link, a.mhz * 1e6)
    ready, err, ovr = b.resync()
    print(f"link up: hbm_ready={ready}")
    if not ready:
        sys.exit("HBM not calibrated")
    if link.ser and round(b.clk / a.baud) != round(b.clk / link.ser.baudrate):
        b.baud(a.baud)
        print(f"link at {b.clk / round(b.clk / a.baud) / 1e6:.2f} Mbaud")
    ncu, q, dd, mx = b.info()
    print(f"bitstream: {ncu} units, D{dd}Q{q}" + (" mx" if mx & 1 else "") + (" packed" if mx & 2 else "")
          + (" tile reference" if mx & 4 else ""))
    if a.info:
        return
    power = None
    if a.power:
        from board_power import I2C, PowerSampler
        i2c = I2C(b, 0)
        if not i2c.present():
            sys.exit("--power: no I2C engine in this bitstream")
        if i2c.sda_low() and not i2c.recover():
            sys.exit("--power: I2C SDA held low, bus clear failed")
        power = PowerSampler(i2c)
        print(power.describe())
    ok = True
    for d in a.dirs:
        ok &= run_case(b, d, a.steps, not a.no_check, power, a.idle)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
