#!/usr/bin/env python3
"""The acceptance test of the paper (Section "Verification") applied to
model/lbmref, the C model the RTL is bit-identical to.

    e0_check.py gen     WORK [cases...]   write the setups and WORK/jobs.txt
    e0_check.py run     WORK [-j N]       run the jobs not yet done
    e0_check.py summary WORK              e/eps per case and configuration

cases.py and compare.py are the versions of the acceptance test this model
was checked with; setup() turns the cases into the inputs of the C model
(LBM_SETUP in lbmref.c) and verdict() applies the rule:

  eps = max(0.1 d, floor), d = fp64_N against fp64_2N (diffusive refinement);
  floors 1e-3 (relative L2 of u; wake period), 1e-2 (wake amplitude);
  L2 at the 20 snapshots, worst e/eps; wakes: period and amplitude of u_y at
  the probe over the second half; pass when the worst e/eps <= 1.

Runs (all lbmref, the case's own physics: Guo forcing with F = force_x/3,
bounce-back walls, moving top wall):
  fp64_N    FP64 compute and storage, no shifting      (the reference)
  fp64_2N   the same on the grid refined twice         (d)
  fp32      FP32 compute and storage, shifted
  mx        FP32 compute, mx storage K = 11 NC = 0 F = 8
  mx_sS     the same with random stream S = 1..7 (LBM_MX_SEED)
  mx_pack   mx through the packed rows (LBM_MX_PACK=1)
"""
import math, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cases as C
import compare

SNAPS, PROBE_EVERY = 20, 10
KAPPA, FLOOR_FIELD, FLOOR_PERIOD, FLOOR_AMP = 0.1, 1e-3, 1e-3, 1e-2

# name -> (refinement, lbmref STORAGE SHIFT COMPUTE, extra environment)
CONFIGS = {
    "fp64_N": (1, ["fp64", "0", "fp64"], {}),
    "fp64_2N": (2, ["fp64", "0", "fp64"], {}),
    "fp32": (1, ["fp32", "1", "fp32"], {}),
    "mx": (1, ["mx", "1", "fp32"], {"LBM_MX_K": "11", "LBM_MX_NC": "0", "LBM_MX_F": "8"}),
}
# mx through the packed rows (LBM_MX_PACK=1): the same run, read from
# the packed image every step; its fields must equal those of mx
CONFIGS["mx_pack"] = (1, ["mx", "1", "fp32"], {"LBM_MX_K": "11", "LBM_MX_NC": "0", "LBM_MX_F": "8",
                                               "LBM_MX_PACK": "1"})
# tile reference (LBM_MX_REF): the fields must equal
# those of mx (mx_k12_ref those of mx_k12); only the widths change
_MX = {"LBM_MX_K": "11", "LBM_MX_NC": "0", "LBM_MX_F": "8"}
for _n, _e in (("mx_ref", {"LBM_MX_REF": "1"}),
               ("mx_ref_k1", {"LBM_MX_REF": "1", "LBM_MX_REF_EVERY": "1"}),
               ("mx_ref_b2", {"LBM_MX_REF": "1", "LBM_MX_REF_TILE": "2"}),
               ("mx_ref_rand", {"LBM_MX_REF": "2"}),
               ("mx_ref_pack", {"LBM_MX_REF": "1", "LBM_MX_PACK": "1"}),
               ("mx_k12", {"LBM_MX_K": "12"}),
               ("mx_k12_ref", {"LBM_MX_K": "12", "LBM_MX_REF": "1"})):
    CONFIGS[_n] = (1, ["mx", "1", "fp32"], dict(_MX, **_e))
# mx with other streams of random bits (dither and force rounding)
for _s in range(1, 8):
    CONFIGS["mx_s%d" % _s] = (1, ["mx", "1", "fp32"], {"LBM_MX_K": "11", "LBM_MX_NC": "0", "LBM_MX_F": "8",
                                                        "LBM_MX_SEED": str(_s)})


def parse_params(path):
    p = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        p[k.strip()] = v.strip()
    return p


def ev(expr, x, y):
    e = expr.replace("&&", " and ")
    return eval(e, {"__builtins__": {}}, dict(x=x, y=y, cos=math.cos, sin=math.sin,
                                               floor=math.floor))


def setup(name, r, d):
    """The inputs of lbmref (LBM_SETUP) for one case."""
    os.makedirs(d, exist_ok=True)
    steps, probe = C.write_case(name, r, os.path.join(d, "params.txt"), os.path.join(d, "obst.txt"))
    p = parse_params(os.path.join(d, "params.txt"))
    nx, ny = int(p["nx"]), int(p["ny"])
    solid = compare.read_obst(os.path.join(d, "obst.txt"))
    obst = bytearray(nx * ny)
    for (x, y) in solid:
        obst[y * nx + x] = 1
    open(os.path.join(d, "obst.bin"), "wb").write(bytes(obst))
    top = p.get("BC_TOP_TYPE") == "MOVING_WALL"
    if top:
        # the bottom wall of these cases is MOVING_WALL with u = 0, which is
        # what bounce-back already writes
        assert float(p["BC_BOTTOM_UX"]) == 0 and float(p["BC_BOTTOM_UY"]) == 0
        assert float(p["BC_TOP_UY"]) == 0
        wall = bytearray(nx * ny)
        for x in range(nx):
            i = (ny - 1) * nx + x
            if obst[i] and ev(p["BC_TOP_WHERE"], x, ny - 1):
                wall[i] = 1
        open(os.path.join(d, "wall.bin"), "wb").write(bytes(wall))
    assert float(p["FORCE_Y"]) == 0 and float(p["INIT_RHO"]) == 1.0
    ux, uy = p["INIT_UX"], p["INIT_UY"]
    if not (ux in ("0", "0.0") and uy in ("0", "0.0")):
        buf = bytearray()
        for y in range(ny):
            for x in range(nx):
                buf += struct.pack("<3d", 1.0, ev(ux, x, y), ev(uy, x, y))
        open(os.path.join(d, "init.bin"), "wb").write(bytes(buf))
    with open(os.path.join(d, "setup.txt"), "w") as f:
        f.write("nx %d\nny %d\niters %d\nomega %s\ndensity %s\nforce_x %s\n"
                % (nx, ny, int(p["maxIters"]), p["omega"], p["density"], p["FORCE_X"]))
        if top:
            f.write("top_wall 1\ntop_ux %s\n" % p["BC_TOP_UX"])
        if probe:
            f.write("probe_x %d\nprobe_y %d\n" % probe)
    return steps, probe


def gen(work, names):
    exe = os.path.join(MODEL, "lbmref")
    jobs = []
    for name in names:
        for cfg, (r, args, env) in CONFIGS.items():
            d = os.path.abspath(os.path.join(work, name, cfg))
            steps, probe = setup(name, r, d)
            envs = dict(env, LBM_SETUP=".", LBM_OUT=".", LBM_FIELDS_EVERY=str(steps // SNAPS),
                        LBM_PROBE_EVERY=str(PROBE_EVERY * r * r))
            with open(os.path.join(d, "run.sh"), "w") as f:
                f.write("#!/bin/sh\ncd \"$(dirname \"$0\")\"\nrm -rf fields\n%s %s %s %s > run.log 2> err.log\n"
                        "echo $? > rc\n" % (" ".join("%s=%s" % kv for kv in envs.items()), exe, name,
                                            " ".join(args)))
            os.chmod(os.path.join(d, "run.sh"), 0o755)
            jobs.append((C.CASES[name]["nx"] * C.CASES[name]["ny"] * steps * r ** 4, d))
    jobs.sort(reverse=True)
    with open(os.path.join(work, "jobs.txt"), "w") as f:
        f.write("\n".join(d for _, d in jobs) + "\n")
    print("%d runs in %s" % (len(jobs), work))


def ok(d):
    try:
        return open(os.path.join(d, "rc")).read().strip() == "0"
    except OSError:
        return False


def run(work, nproc):
    jobs = [l.strip() for l in open(os.path.join(work, "jobs.txt")) if l.strip()]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(j, "rc"))]
    log = open(os.path.join(work, "progress.log"), "a")

    def one(d):
        t0 = time.time()
        subprocess.call([os.path.join(d, "run.sh")])
        log.write("%s done %s rc=%s %.0fs\n" % (time.strftime("%H:%M:%S"), os.path.relpath(d, work),
                                                open(os.path.join(d, "rc")).read().strip(), time.time() - t0))
        log.flush()

    with ThreadPoolExecutor(nproc) as ex:
        list(ex.map(one, jobs))
    log.write("%s ALL DONE\n" % time.strftime("%H:%M:%S"))


def verdict(work, name, cfg):
    """The verdict of the acceptance test: worst e/eps <= 1."""
    base = os.path.join(work, name)
    a, ref, fine = (os.path.join(base, c) for c in (cfg, "fp64_N", "fp64_2N"))
    if not (ok(a) and ok(ref) and ok(fine)):
        return None
    if C.CASES[name]["wake"]:
        d = compare.probe(os.path.join(ref, "probe.csv"), os.path.join(fine, "probe.csv"))
        e = compare.probe(os.path.join(a, "probe.csv"), os.path.join(ref, "probe.csv"))
        ep, ea = max(KAPPA * d["e_period"], FLOOR_PERIOD), max(KAPPA * d["e_amp"], FLOOR_AMP)
        worst = max(e["e_period"] / ep, e["e_amp"] / ea)
        return worst, "period %.2e (eps %.1e), amplitude %.2e (eps %.1e)" % (e["e_period"], ep, e["e_amp"], ea)
    dd = dict((r[0], r[1]) for r in compare.fields(ref, fine)[1])
    worst, det = 0.0, ""
    for (it, e_l2, _, _) in compare.fields(a, ref)[1]:
        if it == 0 or it not in dd:
            continue
        eps = max(KAPPA * dd[it], FLOOR_FIELD)
        if e_l2 / eps > worst:
            worst, det = e_l2 / eps, "worst at iter %d: e_u %.2e (eps %.1e)" % (it, e_l2, eps)
    return worst, det


def summary(work):
    print("%-13s %-7s %-5s %-8s %s" % ("case", "run", "pass", "e/eps", "detail"))
    for name in C.CASES:
        for cfg in CONFIGS:
            if cfg.startswith("fp64_"):
                continue
            v = verdict(work, name, cfg)
            if v:
                print("%-13s %-7s %-5s %-8.3g %s" % (name, cfg, "PASS" if v[0] <= 1 else "FAIL", v[0], v[1]))


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    cmd, work, rest = a[0], a[1], a[2:]
    if cmd == "gen":
        gen(work, rest or list(C.CASES))
    elif cmd == "run":
        run(work, int(rest[1]) if rest[:1] == ["-j"] else os.cpu_count())
    elif cmd == "summary":
        summary(work)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
