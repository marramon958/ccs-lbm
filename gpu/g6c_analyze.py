"""Rate and energy per update from g6c_same.sh (our kernels, and FluidX3D
windows in the output format of fluidx3d/bench_setup.cpp): median board
power over [T0 + 1 s, T1] of each window."""
import sys, re, datetime, statistics as st
d = sys.argv[1]
P = []
for line in open(f"{d}/power.csv"):
    p = [x.strip() for x in line.split(",")]
    try:
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1000
        P.append((t, float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    except (ValueError, IndexError):
        pass
mk = dict(l.strip().split("=") for l in open(f"{d}/marks.txt"))
idle = st.median([p[1] for p in P if int(mk["IDLE0"]) + 2000 <= p[0] <= int(mk["IDLE1"])])
print(f"samples {len(P)}; idle {idle:.1f} W")
print("tag case window MLUPS P_med W SMclk_med temp_max nJ/update nJ/update_above_idle")
win = {}
for l in open(f"{d}/bench.log"):
    a = l.rstrip("\n").split(" ", 1)
    if len(a) < 2 or a[0] == "==":
        continue
    tag = a[0]
    m = re.search(r"F6 NX=(\d+) NY=(\d+) steps=\d+ T0=(\d+) T1=(\d+) MLUPS=([\d.]+)", l)
    if m:   # FluidX3D (fluidx3d/ set-up): one window
        win.setdefault((tag, "fx_" + m.group(1)), []).append([int(m.group(3)), int(m.group(4)), float(m.group(5))])
        continue
    m = re.search(r"MARK (\S+) \S+ T0=(\d+) T1=(\d+)", l)
    if m:
        win.setdefault((tag, m.group(1)), []).append([int(m.group(2)), int(m.group(3)), None])
        continue
    f = a[1].split(",")
    if len(f) > 11 and f[6] == "fast":
        w = win[(tag, f[1])][-1]
        w[2] = float(f[10])
for (tag, case), ws in win.items():
    for j, (t0, t1, ml) in enumerate(ws):
        s = [p for p in P if t0 + 1000 <= p[0] <= t1]
        pm = st.median([p[1] for p in s])
        print(f"{tag:6s} {case:13s} {j} {ml:8.1f} {pm:6.1f} {st.median([p[2] for p in s]):5.0f} {max(p[4] for p in s):3.0f} "
              f"{pm / ml * 1e3:6.2f} {(pm - idle) / ml * 1e3:6.2f}")
