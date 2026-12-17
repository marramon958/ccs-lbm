#!/usr/bin/env python3
"""Generate the streaming + collision datapath of one LBM cell as a fully
pipelined SystemVerilog module (one cell per cycle, no stall).

The operation order is the one of fpga/model/lbmref.c (sim_step): every
operation there is one FP unit here, so the RTL is identical to the bit to
the model. Operands are delay-balanced; constants fold only when every
operand is a constant (IEEE-exact, in the compute format).

  gen_collide.py --lattice d2q9 [--ew 8 --mw 23] [--shift 1]
                 [--xlat-add 0 --xlat-mul 0 --xlat-div 0] [--out DIR]
"""
import argparse
import math
import os
from fractions import Fraction

LATTICES = {
    "d2q9": dict(d=2, c=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0),
                         (1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0)],
                 w=[4.0 / 9] + [1.0 / 9] * 4 + [1.0 / 36] * 4),
    "d3q19": dict(d=3, c=[(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                          (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, -1),
                          (1, 0, -1), (-1, 0, 1), (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)],
                  w=[1.0 / 3] + [1.0 / 18] * 6 + [1.0 / 36] * 12),
}


class Fmt:
    """IEEE-like format: exact rounding (RNE, subnormals) and encoding."""

    def __init__(self, ew, mw):
        self.ew, self.mw = ew, mw
        self.bias = (1 << (ew - 1)) - 1
        self.bits = 1 + ew + mw

    def round(self, x):
        """x (Fraction or float, finite) rounded to the format, as Fraction."""
        x = Fraction(x)
        if x == 0:
            return Fraction(0)
        s = -1 if x < 0 else 1
        a = abs(x)
        e = math.floor(math.log2(a))
        while Fraction(2) ** e > a:
            e -= 1
        while Fraction(2) ** (e + 1) <= a:
            e += 1
        e = max(e, 1 - self.bias)
        q = Fraction(2) ** (e - self.mw)
        n = a / q
        fl = math.floor(n)
        rem = n - fl
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2):
            fl += 1
        r = fl * q
        emax = (1 << self.ew) - 2 - self.bias
        if r >= Fraction(2) ** (emax + 1):
            raise ValueError("overflow in constant folding")
        return s * r

    def encode(self, v, neg_zero=False):
        v = Fraction(v)
        sign = 1 if (v < 0 or (v == 0 and neg_zero)) else 0
        a = abs(v)
        if a == 0:
            return sign << (self.ew + self.mw)
        e = math.floor(math.log2(a))
        while Fraction(2) ** e > a:
            e -= 1
        while Fraction(2) ** (e + 1) <= a:
            e += 1
        if e < 1 - self.bias:          # subnormal
            m = a / Fraction(2) ** (1 - self.bias - self.mw)
            assert m.denominator == 1
            return (sign << (self.ew + self.mw)) | int(m)
        m = a / Fraction(2) ** (e - self.mw)
        assert m.denominator == 1
        return (sign << (self.ew + self.mw)) | ((e + self.bias) << self.mw) | (int(m) - (1 << self.mw))


class Val:
    def __init__(self, name, t, const=None, static=False, width=None):
        self.name, self.t, self.const, self.static, self.width = name, t, const, static, width
        self.maxdelay = 0


class Gen:
    def __init__(self, fmt, lat):
        self.fmt, self.lat = fmt, lat
        self.vals, self.ops, self.cse = [], [], {}
        self.n = 0
        self.count = {"add": 0, "mul": 0, "div": 0}

    def _new(self, base, t, **kw):
        self.n += 1
        v = Val(f"{base}_{self.n}", t, **kw)
        self.vals.append(v)
        return v

    def inp(self, name, width=None, static=False):
        v = Val(name, 0, static=static, width=width)
        self.vals.append(v)
        return v

    def const(self, x):
        x = self.fmt.round(x)
        key = ("const", x)
        if key not in self.cse:
            self.cse[key] = Val(f"32'h{self.fmt.encode(x):0{(self.fmt.bits + 3) // 4}x}", 0, const=x)
        return self.cse[key]

    def _ready(self, *vs):
        return max([v.t for v in vs if v.const is None and not v.static] or [0])

    def _use(self, v, T):
        if v.const is not None or v.static:
            return v.name
        d = T - v.t
        assert d >= 0
        v.maxdelay = max(v.maxdelay, d)
        return v.name if d == 0 else f"{v.name}_dl[{d}]"

    def op(self, kind, a, b):
        """kind in add, sub, mul, div: R(a op b) with the model's rounding."""
        if a.const is not None and b.const is not None:
            x = {"add": lambda: a.const + b.const, "sub": lambda: a.const - b.const,
                 "mul": lambda: a.const * b.const, "div": lambda: a.const / b.const}[kind]()
            return self.const(x)
        # 0 + x and 0 - x: x or -x, with a zero result +0 (no FP unit)
        if a.const == 0 and kind in ("add", "sub"):
            return self.unary("p0" if kind == "add" else "neg0", b)
        key = (kind, a.name, b.name)
        if key in self.cse:
            return self.cse[key]
        T = self._ready(a, b)
        unit = "add" if kind in ("add", "sub") else kind
        L = self.lat[unit]
        y = self._new(kind, T + L)
        self.ops.append((unit, kind, y, self._use(a, T), self._use(b, T), T))
        self.count[unit] += 1
        self.cse[key] = y
        return y

    def unary(self, kind, a):
        key = (kind, a.name)
        if key in self.cse:
            return self.cse[key]
        T = self._ready(a)
        y = self._new(kind, T)
        self.ops.append((kind, kind, y, self._use(a, T), None, T))
        self.cse[key] = y
        return y

    def mux(self, sel, a, b):
        """sel ? a : b (sel: a 1-bit value)."""
        T = self._ready(sel, a, b)
        y = self._new("mux", T)
        self.ops.append(("mux", "mux", y, self._use(a, T), self._use(b, T), T, self._use(sel, T)))
        return y

    def delayed(self, v, T):
        return self._use(v, T)



def base_lat(unit, fmt):
    """Latency of fp_add / fp_mul / fp_div with XLAT = 0 (their LATENCY);
    fmt has the fraction width mw."""
    return {"add": 9, "mul": 8, "div": fmt.mw + 9}[unit]

def build(lat_name, shift, fmt, lat):
    L = LATTICES[lat_name]
    Q, D, c, w = len(L["c"]), L["d"], L["c"], L["w"]
    opp = [next(p for p in range(Q) if all(c[p][k] == -c[q][k] for k in range(3))) for q in range(Q)]
    g = Gen(fmt, lat)
    ctr = [g.inp(f"ctr[{q}]") for q in range(Q)]
    nb = [g.inp(f"nb[{q}]") for q in range(Q)]
    nbs = [g.inp(f"nbs[{q}]", width=1) for q in range(Q)]
    om, cs = g.inp("om", static=True), g.inp("cs", static=True)
    halfF = [g.inp(f"halfF[{k}]", static=True) for k in range(D)]
    Fc = [g.inp(f"Fc[{k}]", static=True) for k in range(D)]
    cF = [g.inp(f"cF[{q}]", static=True) for q in range(Q)]

    # streaming (pull) with halfway bounce-back
    gq = []
    for q in range(Q):
        if all(x == 0 for x in c[q]):
            gq.append(nb[q])
        else:
            bb = g.op("add", ctr[opp[q]], nb[q])
            gq.append(g.mux(nbs[q], bb, nb[q]))
    # moments in direction order
    zero = g.const(0)
    m0 = zero
    j = [zero] * D
    for q in range(Q):
        m0 = g.op("add", m0, gq[q])
        for k in range(D):
            if c[q][k]:
                j[k] = g.op("add" if c[q][k] > 0 else "sub", j[k], gq[q])
    one = g.const(1)
    if shift:
        drho = m0
        rho = g.op("add", one, drho)
    else:
        rho = m0
        drho = g.op("sub", m0, one)
    u = [g.op("div", g.op("add", j[k], halfF[k]), rho) for k in range(D)]
    usq = g.op("mul", u[0], u[0])
    for k in range(1, D):
        usq = g.op("add", usq, g.op("mul", u[k], u[k]))
    t3 = g.op("mul", g.const(1.5), usq)
    uF = g.op("mul", u[0], Fc[0])
    for k in range(1, D):
        uF = g.op("add", uF, g.op("mul", u[k], Fc[k]))
    outs = []
    for q in range(Q):
        cu = zero
        for k in range(D):
            if c[q][k]:
                cu = g.op("add" if c[q][k] > 0 else "sub", cu, u[k])
        wq = g.const(w[q])
        poly = g.op("sub", g.op("add", g.op("mul", g.const(3.0), cu),
                                g.op("mul", g.const(4.5), g.op("mul", cu, cu))), t3)
        if shift:
            eq = g.op("add", g.op("mul", wq, drho), g.op("mul", g.op("mul", wq, rho), poly))
        else:
            eq = g.op("mul", g.op("mul", wq, rho), g.op("add", one, poly))
        S = g.op("mul", wq, g.op("add", g.op("mul", g.const(3.0), g.op("sub", cF[q], uF)),
                                 g.op("mul", g.const(9.0), g.op("mul", cu, cF[q]))))
        out = g.op("add", g.op("sub", gq[q], g.op("mul", om, g.op("sub", gq[q], eq))),
                   g.op("mul", cs, S))
        outs.append(out)
    return g, Q, D, outs


def emit_pkg(lat_name, fmt, T):
    L = LATTICES[lat_name]
    Q, D, c = len(L["c"]), L["d"], L["c"]
    arr = lambda k: "'{" + ", ".join(str(v[k]) for v in c) + "}"
    return "\n".join([
        "// Generated by fpga/gen/gen_collide.py -- do not edit.",
        f"// Lattice {lat_name.upper()}: sizes and directions, in the order of the model.",
        "package lbm_lat_pkg;",
        f"    localparam int Q = {Q};",
        f"    localparam int D = {D};",
        f"    localparam int SW = {fmt.bits};            // storage bits per population",
        f"    localparam int RECW = {recw(Q, fmt.bits)};  // record bits",
        f"    localparam int DP_LATENCY = {T};",
        f"    localparam int CX [Q] = {arr(0)};",
        f"    localparam int CY [Q] = {arr(1)};",
        f"    localparam int CZ [Q] = {arr(2)};",
        "endpackage", ""])


def recw(Q, sw, dw=256):
    """Record bits: Q populations and the solid flag, in whole AXI beats."""
    return -(-(Q * sw + 1) // dw) * dw


def emit(g, Q, D, outs, name, fmt, lat, shift):
    W = fmt.bits
    T = max(o.t for o in outs)
    out_refs = [g.delayed(v, T) for v in outs]   # before the delay lines are emitted
    o = []
    o.append(f"// Generated by fpga/gen/gen_collide.py -- do not edit.")
    o.append(f"// Streaming (pull, halfway bounce-back) and BGK + Guo collision of one")
    o.append(f"// cell, the operation order of fpga/model/lbmref.c, shift={shift},")
    o.append(f"// compute format E{fmt.ew}M{fmt.mw}. One cell per cycle, latency {T}.")
    o.append(f"// FP units: {g.count['add']} add, {g.count['mul']} mul, {g.count['div']} div.")
    o.append(f"// Record: population q in bits [q*SW +: SW], solid flag in bit Q*SW.")
    o.append(f"module {name} #(")
    o.append(f"    parameter int RECW = {recw(Q, W)}, // record bits (whole 256-bit beats)")
    o.append(f"    parameter int SW = {W}         // storage bits per population")
    o.append(f") (")
    o.append(f"    input  logic                  clk,")
    o.append(f"    input  logic                  in_valid,")
    o.append(f"    input  logic                  in_solid,      // centre cell is solid: pass the record")
    o.append(f"    input  logic [RECW-1:0]       in_rec,        // centre record")
    o.append(f"    input  logic [{Q-1}:0][{W-1}:0]     ctr,           // centre populations")
    o.append(f"    input  logic [{Q-1}:0][{W-1}:0]     nb,            // word q of the cell at x - c_q")
    o.append(f"    input  logic [{Q-1}:0]            nbs,           // that cell is solid")
    o.append(f"    input  logic [{W-1}:0]            om, cs,")
    o.append(f"    input  logic [{D-1}:0][{W-1}:0]     halfF, Fc,")
    o.append(f"    input  logic [{Q-1}:0][{W-1}:0]     cF,")
    o.append(f"    output logic                  out_valid,")
    o.append(f"    output logic [RECW-1:0]       out_rec")
    o.append(f");")
    o.append(f"    localparam int LATENCY = {T};")
    for v in g.vals:
        if v.const is not None or v.static or v.name.startswith(("ctr[", "nb[", "nbs[")):
            continue
        o.append(f"    logic [{W-1}:0] {v.name};")
    # delay lines
    for v in g.vals:
        if v.maxdelay == 0 or v.const is not None or v.static:
            continue
        w = 1 if v.width == 1 else W
        nm = v.name.replace("[", "_").replace("]", "")
        o.append(f"    logic [{w-1}:0] {nm}_dl [1:{v.maxdelay}];")
        o.append(f"    always_ff @(posedge clk) begin")
        o.append(f"        {nm}_dl[1] <= {v.name};")
        if v.maxdelay > 1:
            o.append(f"        for (int i = 2; i <= {v.maxdelay}; i++) {nm}_dl[i] <= {nm}_dl[i-1];")
        o.append(f"    end")
    ren = lambda s: s if s is None else (s.replace("[", "_", 1).replace("]", "", 1)
                                         if "_dl[" in s and s.startswith(("ctr[", "nb[", "nbs[")) else s)
    for i, op in enumerate(g.ops):
        unit, kind, y, a, b, t = op[:6]
        a, b = ren(a), ren(b)
        if unit == "add":
            o.append(f"    fp_add #(.EW({fmt.ew}), .MW({fmt.mw}), .XLAT({lat['add'] - base_lat('add', fmt)})) u{i} (.clk, .a({a}), .b({b}), .sub(1'b{1 if kind == 'sub' else 0}), .y({y.name}));")
        elif unit == "mul":
            o.append(f"    fp_mul #(.EW({fmt.ew}), .MW({fmt.mw}), .XLAT({lat['mul'] - base_lat('mul', fmt)})) u{i} (.clk, .a({a}), .b({b}), .y({y.name}));")
        elif unit == "div":
            o.append(f"    fp_div #(.EW({fmt.ew}), .MW({fmt.mw}), .XLAT({lat['div'] - base_lat('div', fmt)})) u{i} (.clk, .a({a}), .b({b}), .y({y.name}));")
        elif unit == "p0":
            o.append(f"    assign {y.name} = {a}[{W-2}:0] == 0 ? '0 : {a};")
        elif unit == "neg0":
            o.append(f"    assign {y.name} = {a}[{W-2}:0] == 0 ? '0 : {{~{a}[{W-1}], {a}[{W-2}:0]}};")
        elif unit == "mux":
            sel = ren(op[6])
            o.append(f"    assign {y.name} = {sel} ? {a} : {b};")
    # valid, solid and record passthrough
    o.append(f"    logic v_dl [1:{T}];")
    o.append(f"    logic s_dl [1:{T}];")
    o.append(f"    logic [RECW-1:0] r_dl [1:{T}];")
    o.append(f"    always_ff @(posedge clk) begin")
    o.append(f"        v_dl[1] <= in_valid; s_dl[1] <= in_solid; r_dl[1] <= in_rec;")
    o.append(f"        for (int i = 2; i <= {T}; i++) begin")
    o.append(f"            v_dl[i] <= v_dl[i-1]; s_dl[i] <= s_dl[i-1]; r_dl[i] <= r_dl[i-1];")
    o.append(f"        end")
    o.append(f"    end")
    o.append(f"    assign out_valid = v_dl[{T}];")
    o.append(f"    always_comb begin")
    o.append(f"        out_rec = '0;")
    o.append(f"        if (s_dl[{T}]) out_rec = r_dl[{T}];")
    o.append(f"        else begin")
    for q, r in enumerate(out_refs):
        o.append(f"            out_rec[{q}*SW +: SW] = SW'({r});")
    o.append(f"        end")
    o.append(f"    end")
    o.append(f"endmodule")
    return "\n".join(o) + "\n", T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default="d2q9", choices=LATTICES)
    ap.add_argument("--ew", type=int, default=8)
    ap.add_argument("--mw", type=int, default=23)
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--xlat-add", type=int, default=0, help="extra output registers of the adders")
    ap.add_argument("--xlat-mul", type=int, default=0)
    ap.add_argument("--xlat-div", type=int, default=0)
    ap.add_argument("--out", help="output directory (default rtl/gen/<lattice>)")
    a = ap.parse_args()
    fmt = Fmt(a.ew, a.mw)
    # unit latencies (fp_add, fp_mul: 6; fp_div: MW + 8) plus extra registers
    lat = {"add": base_lat("add", a) + a.xlat_add, "mul": base_lat("mul", a) + a.xlat_mul,
           "div": base_lat("div", a) + a.xlat_div}
    g, Q, D, outs = build(a.lattice, a.shift, fmt, lat)
    out = a.out or os.path.join(os.path.dirname(__file__), "..", "rtl", "gen", a.lattice)
    src, T = emit(g, Q, D, outs, "lbm_dp", fmt, lat, a.shift)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "lbm_dp.sv"), "w") as f:
        f.write(src)
    with open(os.path.join(out, "lbm_lat_pkg.sv"), "w") as f:
        f.write(emit_pkg(a.lattice, fmt, T))
    print(f"{a.lattice}: latency {T}, {g.count['add']} add, {g.count['mul']} mul, {g.count['div']} div")


if __name__ == "__main__":
    main()
