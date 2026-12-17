# The reference cases of the acceptance test, as the model was checked with.
#!/usr/bin/env python3
"""Reference cases, written at refinement factor r = 1 or 2.

Refinement uses diffusive scaling: every coarse cell becomes an r x r block,
the number of steps grows by r^2, omega is unchanged, lattice velocities
shrink by 1/r and body forces by 1/r^3. Coarse cell i has its centre at fine
coordinate r*i + (r-1)/2, so expressions are written in coarse coordinates
X = (x - (r-1)/2)/r and Y likewise; conditions on cells use floor(x/r).

The physics of each case is chosen so that it has a clear reference:
  - rho0 = 1 everywhere;
  - Poiseuille and Couette are x-invariant, so nx = 16, and they run to the
    steady state (two viscous times H^2/nu); Couette starts from rest;
  - the cylinders sit in a channel with walls, driven by a uniform body force
    from an initial parabolic profile, at Re_D about 100 and Mach about 0.07.
"""
import math

PI = "3.141592653589793"


def omega_from_nu(nu):
    return 1.0 / (3.0 * nu + 0.5)


def nu_from_omega(om):
    return (1.0 / om - 0.5) / 3.0


def walls_tb(nx, ny):
    return {(x, 0) for x in range(nx)} | {(x, ny - 1) for x in range(nx)}


def disc(cx, cy, rad):
    pts = set()
    for y in range(int(cy - rad - 1), int(cy + rad + 2)):
        for x in range(int(cx - rad - 1), int(cx + rad + 2)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                pts.add((x, y))
    return pts


# Body force: the code adds F/9 and F/36 to the populations (Bristol
# accelerate_flow), a net acceleration of F/3 per step.
def force_for_umax(umax, h, nu):
    return 3.0 * 8.0 * nu * umax / (h * h)


def force_for_umean(umean, h, nu):
    return 3.0 * 12.0 * nu * umean / (h * h)


def _cases():
    c = {}
    # Poiseuille: periodic in x, walls at y = 0 and ny-1 (halfway bounce-back,
    # H = ny - 2), body force, u_max = 0.01 at steady state.
    nx, ny, om = 16, 60, 1.0
    nu, h = nu_from_omega(om), ny - 2
    c["poiseuille"] = dict(
        nx=nx, ny=ny, omega=om, steps=int(2 * h * h / nu) // 1000 * 1000,
        force=force_for_umax(0.01, h, nu), force_expr=None,
        init_ux="0", init_uy="0", obst=walls_tb(nx, ny), probe=None, wake=False)
    # Couette: bottom wall still, top wall at 0.01, from rest.
    c["couette"] = dict(
        nx=nx, ny=ny, omega=om, steps=c["poiseuille"]["steps"],
        force=0.0, force_expr=None, init_ux="0", init_uy="0",
        top=("0.01", "1"), obst=walls_tb(nx, ny), probe=None, wake=False)
    # Taylor-Green: fully periodic, U0 = 0.01, one decay time.
    n = 128
    c["taylor_green"] = dict(
        nx=n, ny=n, omega=1.0, steps=1000, force=0.0, force_expr=None,
        init_ux="-0.01*cos(2*%s*X/%d)*sin(2*%s*Y/%d)" % (PI, n, PI, n),
        init_uy="0.01*sin(2*%s*X/%d)*cos(2*%s*Y/%d)" % (PI, n, PI, n),
        obst=set(), probe=None, wake=False)
    # Lid-driven cavity, Re = 100 on the 78-cell interior, lid at 0.1.
    n = 80
    obst = walls_tb(n, n) | {(0, y) for y in range(n)} | {(n - 1, y) for y in range(n)}
    c["cavity"] = dict(
        nx=n, ny=n, omega=omega_from_nu(0.1 * (n - 2) / 100.0), steps=50000,
        force=0.0, force_expr=None, init_ux="0", init_uy="0",
        top=("0.1", "FX>0 && FX<%d" % (n - 1)), obst=obst, probe=None, wake=False)
    # Cylinders in a channel, Re_D = 100 at u_mean = 0.04.
    # The force of an empty channel is multiplied by a drag factor found with
    # FP64 runs (error_control/e0.py report notes): with it the mean channel
    # velocity settles at about 0.04 (cyl1 0.040, cyl2 0.038).
    for name, nx, ny, cyls, probe, drag in (
            ("cyl1", 240, 60, [(60, 30, 8)], (110, 34), 5.5),
            ("cyl2", 320, 80, [(90, 40, 9), (150, 40, 9)], (210, 44), 8.0)):
        d = 2 * cyls[0][2] + 1
        h = ny - 2
        nu = 0.04 * d / 100.0
        um = 1.5 * 0.04
        obst = walls_tb(nx, ny)
        for (cx, cy, rad) in cyls:
            obst |= disc(cx, cy, rad)
        c[name] = dict(
            nx=nx, ny=ny, omega=omega_from_nu(nu), steps=40000,
            force=drag * force_for_umean(0.04, h, nu), force_expr=None,
            # parabolic profile between the walls (fluid rows 1..ny-2)
            init_ux="%.17g*4*(Y-0.5)*(%d-0.5-Y)/(%d*%d)" % (um, ny - 1, h, h),
            # a small transverse kick to start the shedding
            init_uy="0.001*sin(2*%s*X/%d)" % (PI, nx),
            obst=obst, probe=probe, wake=True)
    return c


CASES = _cases()


def _expr(e, r, trim=0):
    if e is None:
        return None
    off = (r - 1) / 2.0
    offy = off - trim
    e = e.replace("FX", "floor(x/%d)" % r).replace("FY", "floor((y+%d)/%d)" % (trim, r))
    e = e.replace("X", "((x-%g)/%d)" % (off, r)).replace("Y", "((y-%g)/%d)" % (offy, r))
    return e


def _scale(e, k):
    return e if e in ("0", "0.0") else "%.17g*(%s)" % (k, e)


def write_case(name, r, params_path, obst_path, extra=""):
    """Write params and obstacles of case `name` at refinement r.
    Returns (steps, probe or None) at that refinement."""
    c = CASES[name]
    # Cases with a moving wall keep one-cell walls at y = 0 and ny-1 when
    # refined: the moving-wall condition acts on the outermost row, so the
    # outer (r-1) fine rows of each wall are dropped. The wall stays at the
    # same physical place (halfway between the solid and the fluid row).
    trim = (r - 1) if "top" in c else 0
    nx, ny = c["nx"] * r, c["ny"] * r - 2 * trim
    lines = [
        "nx = %d" % nx, "ny = %d" % ny, "maxIters = %d" % (c["steps"] * r * r),
        "reynolds_dim = %d" % ny, "density = 1.0", "omega = %.17g" % c["omega"],
        "FORCE_X = %.17g" % (c["force"] / r ** 3), "FORCE_Y = 0.0",
        "INIT_RHO = 1.0",
        "INIT_UX = %s" % _scale(_expr(c["init_ux"], r, trim), 1.0 / r),
        "INIT_UY = %s" % _scale(_expr(c["init_uy"], r, trim), 1.0 / r),
    ]
    if "top" in c:
        ux, where = c["top"]
        lines += ["BC_TOP_TYPE = MOVING_WALL", "BC_TOP_UX = %.17g" % (float(ux) / r),
                  "BC_TOP_UY = 0.0", "BC_TOP_WHERE = %s" % _expr(where, r, trim),
                  "BC_BOTTOM_TYPE = MOVING_WALL", "BC_BOTTOM_UX = 0.0",
                  "BC_BOTTOM_UY = 0.0", "BC_BOTTOM_WHERE = 1"]
    with open(params_path, "w") as f:
        f.write("# E0 case %s, refinement %d (error_control/cases.py)\n" % (name, r))
        f.write("\n".join(lines) + "\n" + extra)
    with open(obst_path, "w") as f:
        f.write("%d %d\n" % (nx, ny))
        for (x, y) in sorted(c["obst"]):
            for dy in range(r):
                for dx in range(r):
                    yf = r * y + dy - trim
                    if 0 <= yf < ny:
                        f.write("%d %d\n" % (r * x + dx, yf))
    probe = None
    if c["probe"]:
        probe = (r * c["probe"][0] + (r - 1) // 2, r * c["probe"][1] + (r - 1) // 2 - trim)
    return c["steps"] * r * r, probe


if __name__ == "__main__":
    for k, c in CASES.items():
        nu = nu_from_omega(c["omega"])
        print("%-13s %4dx%-4d steps %6d omega %.4f nu %.5f force %.3e"
              % (k, c["nx"], c["ny"], c["steps"], c["omega"], nu, c["force"]))
