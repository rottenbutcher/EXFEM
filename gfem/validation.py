"""Verification against published reference solutions (plates, columns, shells, solids).

    python -m gfem.validation                 # run all cases, print the comparison table
    python -m gfem.validation --json out.json # also save the results
    python -m gfem.validation --readme README.md   # rewrite the table between the README markers

Every case is a classical benchmark with a reference value from the literature:

* Timoshenko & Woinowsky-Krieger, *Theory of Plates and Shells* (2nd ed., 1959) - plate bending
* Timoshenko & Gere, *Theory of Elastic Stability* (2nd ed., 1961) - plate and column buckling
* Leissa, *Vibration of Plates*, NASA SP-160 (1969) - plate frequencies
* NAFEMS, *The Standard NAFEMS Benchmarks*, TNSB Rev. 3 (1990) - test FV12
* MacNeal & Harder, *A proposed standard set of problems to test finite element accuracy*,
  Finite Elements in Analysis and Design 1 (1985) 3-20 - Scordelis-Lo roof, pinched cylinder
* Taylor & Govindjee, *Solution of clamped rectangular plate problems*, Commun. Numer. Meth.
  Engng 20 (2004) 757-765 - accurate clamped-plate coefficient

Where a commercial code publishes its own result for the same benchmark (verification manuals),
that value is listed next to EXFEM's for comparison ("published FEA").
"""
import time

import numpy as np

E_S, NU_S = 200e3, 0.3          # steel, N/mm^2


# ------------------------------------------------------------------ helpers
def _plate(L, W, nx, ny):
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1)
    X = np.array([[x, y, 0.0] for x in xs for y in ys])
    nid = lambda i, j: i * (ny + 1) + j
    c = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                  for i in range(nx) for j in range(ny)])
    return X, c


def _line(P0, P1, n):
    return np.linspace(P0, P1, n + 1), np.stack([np.arange(n), np.arange(1, n + 1)], 1)


def _pressure_vector(X, c, q, ndof):
    """Consistent nodal forces of a uniform pressure q (-z) on bilinear shell quads."""
    f = np.zeros(ndof)
    for row in c:
        P = X[row]
        area = 0.5 * np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[1]))
        f[np.asarray(row) * 3 + 2] -= q * area / 4
    return f


def _D(E, t, nu):
    return E * t ** 3 / (12 * (1 - nu ** 2))


def _navier_ss_square(kind, terms=4001):
    """Navier series for a simply supported square plate (a = 1, D = 1) at the centre.
    kind='uniform': w = alpha q a^4 / D;  kind='point': w = alpha P a^2 / D."""
    m = np.arange(1, terms + 1, 2, dtype=float)
    M, N = np.meshgrid(m, m, indexing="ij")
    s = np.sin(M * np.pi / 2) * np.sin(N * np.pi / 2)
    if kind == "uniform":
        return float(16 / np.pi ** 6 * np.sum(s / (M * N * (M ** 2 + N ** 2) ** 2)))
    return float(4 / np.pi ** 4 * np.sum(s * s / (M ** 2 + N ** 2) ** 2))


def _result(case, category, quantity, value, reference, source, mesh, element, published=None, unit="", seconds=None):
    err = (value - reference) / reference * 100.0
    return dict(case=case, category=category, quantity=quantity, value=float(value), reference=float(reference),
                error_pct=float(err), source=source, mesh=mesh, element=element, published=published,
                unit=unit, seconds=seconds)


def _solve_static(m, step):
    import gfem
    u, _, info = gfem.StaticSolver(m, verbose=False).solve(step)
    return np.asarray(u).reshape(-1, 3), info


def _ss_plate_bcs(X, a, clamped=False):
    """Edges of an a x a plate in the xy plane: w = 0 and the tangential rotation = 0 (hard simple
    support, Kirchhoff kinematics); clamped also fixes the normal rotation. In-plane rigid body
    motion is removed at two corners; drilling rotations are fixed."""
    tol = 1e-9 * a
    xe = np.nonzero((X[:, 0] < tol) | (X[:, 0] > a - tol))[0]
    ye = np.nonzero((X[:, 1] < tol) | (X[:, 1] > a - tol))[0]
    edge = np.union1d(xe, ye)
    c0 = np.nonzero((X[:, 0] < tol) & (X[:, 1] < tol))[0]
    c1 = np.nonzero((X[:, 0] > a - tol) & (X[:, 1] < tol))[0]
    bcs = [(edge, 2, 0.0), (xe, 3, 0.0), (ye, 4, 0.0), (c0, 0, 0.0), (c0, 1, 0.0), (c1, 1, 0.0),
           (np.arange(len(X)), 5, 0.0)]
    if clamped:
        bcs += [(xe, 4, 0.0), (ye, 3, 0.0)]
    return bcs


def _centre(X, a):
    return int(np.argmin(np.hypot(X[:, 0] - a / 2, X[:, 1] - a / 2)))


# ------------------------------------------------------------------ plates
def plate_ss_uniform(n=16):
    import gfem
    a, t, q = 1000.0, 10.0, 0.01
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(E_S, NU_S), t)
    U, _ = _solve_static(m, gfem.Step(bcs=_ss_plate_bcs(X, a), dloads=[(_pressure_vector(X, c, q, m.ndof),)]))
    w = -U[_centre(X, a), 2]
    alpha = _navier_ss_square("uniform")
    ref = alpha * q * a ** 4 / _D(E_S, t, NU_S)
    return [_result("Simply supported square plate, uniform pressure", "Plate", "centre deflection w [mm]",
                    w, ref, f"Timoshenko & Woinowsky-Krieger (Navier, alpha = {alpha:.5f})",
                    f"{n}x{n}", "S4 (MITC4)",
                    published=dict(code="SOLIDWORKS Simulation", ratio=0.00378550 / 0.00378327))]


def plate_ss_point(n=16):
    import gfem
    a, t, P = 1000.0, 10.0, 1000.0
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(E_S, NU_S), t)
    ic = _centre(X, a)
    U, _ = _solve_static(m, gfem.Step(bcs=_ss_plate_bcs(X, a), loads=[([ic], 2, -P)]))
    w = -U[ic, 2]
    alpha = _navier_ss_square("point")
    ref = alpha * P * a ** 2 / _D(E_S, t, NU_S)
    return [_result("Simply supported square plate, centre point load", "Plate", "centre deflection w [mm]",
                    w, ref, f"Timoshenko & Woinowsky-Krieger (Navier, alpha = {alpha:.5f})",
                    f"{n}x{n}", "S4 (MITC4)",
                    published=dict(code="SOLIDWORKS Simulation", ratio=0.00270293 / 0.00270230))]


def plate_clamped_uniform(n=16):
    import gfem
    a, t, q = 1000.0, 10.0, 0.01
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(E_S, NU_S), t)
    U, _ = _solve_static(m, gfem.Step(bcs=_ss_plate_bcs(X, a, clamped=True),
                                      dloads=[(_pressure_vector(X, c, q, m.ndof),)]))
    w = -U[_centre(X, a), 2]
    ref = 0.0012653 * q * a ** 4 / _D(E_S, t, NU_S)
    return [_result("Clamped square plate, uniform pressure", "Plate", "centre deflection w [mm]",
                    w, ref, "Timoshenko & Woinowsky-Krieger (0.00126); Taylor & Govindjee 2004 (0.0012653)",
                    f"{n}x{n}", "S4 (MITC4)")]


def plate_buckling_ss(n=16):
    import gfem
    a, t = 100.0, 1.0
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(E_S, NU_S), t)
    tol = 1e-9
    edge = np.nonzero((X[:, 0] < tol) | (X[:, 0] > a - tol) | (X[:, 1] < tol) | (X[:, 1] > a - tol))[0]
    left, right = np.nonzero(X[:, 0] < tol)[0], np.nonzero(X[:, 0] > a - tol)[0]
    w = np.full(len(right), a / n)
    w[[0, -1]] *= 0.5
    loads = [([nd], 0, -wi / a) for nd, wi in zip(right, w)]          # unit total force per width
    bcs = [(edge, 2, 0.), (left, 0, 0.), ([0], 1, 0.), (np.arange(len(X)), 5, 0.)]
    r = gfem.buckling(m, gfem.Step(kind="buckle", bcs=bcs, loads=loads, nmodes=2))
    Ncr = r["load_factors"][0] / a                     # total edge force -> force per unit width
    ref = 4 * np.pi ** 2 * _D(E_S, t, NU_S) / a ** 2
    return [_result("Simply supported square plate, uniaxial compression buckling", "Plate",
                    "critical load N_cr [N/mm]", Ncr, ref, "Timoshenko & Gere (k = 4)", f"{n}x{n}", "S4 (MITC4)")]


def plate_modal_ss(n=16):
    import gfem
    a, t, rho = 100.0, 1.0, 7.85e-9
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(E_S, NU_S, density=rho), t)
    tol = 1e-9
    edge = np.nonzero((X[:, 0] < tol) | (X[:, 0] > a - tol) | (X[:, 1] < tol) | (X[:, 1] > a - tol))[0]
    allp = np.arange(len(X))
    bcs = [(edge, 2, 0.), (allp, 0, 0.), (allp, 1, 0.), (allp, 5, 0.)]
    res = gfem.modal(m, gfem.Step(kind="frequency", bcs=bcs, nmodes=3))
    f11 = np.pi / 2 * (2 / a ** 2) * np.sqrt(_D(E_S, t, NU_S) / (rho * t))
    return [_result("Simply supported square plate, 1st natural frequency", "Plate", "f11 [Hz]",
                    res["freq"][0], f11, "Leissa, NASA SP-160", f"{n}x{n}", "S4 (MITC4)")]


def nafems_fv12(n=8):
    """NAFEMS FV12: free thin square plate 10 x 10 x 0.05 m, ux = uy = rz = 0 at all nodes."""
    import gfem
    a, t = 10.0, 0.05
    X, c = _plate(a, a, n, n)
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(200e9, 0.3, density=8000.0), t)
    allp = np.arange(len(X))
    res = gfem.modal(m, gfem.Step(kind="frequency", bcs=[(allp, 0, 0.), (allp, 1, 0.), (allp, 5, 0.)], nmodes=9))
    f = np.asarray(res["freq"][3:9])
    target = np.array([1.622, 2.360, 2.922, 4.233, 4.233, 7.416])
    optistruct = np.array([1.619, 2.394, 2.9896, 4.2315, 4.2315, 7.8002])   # CQUAD4, 8x8 (Altair OS-V 0420)
    e = (f - target) / target
    k = int(np.argmax(np.abs(e)))                       # report the worst of the six elastic modes
    eo = (optistruct - target) / target
    ko = int(np.argmax(np.abs(eo)))
    r = _result("NAFEMS FV12 free thin square plate", "Plate", "modes 4-9 frequencies (worst mode) [Hz]",
                f[k], target[k], "NAFEMS TNSB Rev. 3 (1990), FV12", f"{n}x{n}", "S4 (MITC4)",
                published=dict(code=f"Altair OptiStruct (CQUAD4, 8x8), worst = mode {ko + 4}", ratio=1 + eo[ko])
                if n == 8 else None)
    r["quantity"] = f"f4-f9, worst = mode {k + 4} [Hz]"
    r["modes"] = dict(exfem=f.tolist(), reference=target.tolist(), error_pct=(100 * e).tolist())
    return [r]


def nafems_fv12_fine():
    return nafems_fv12(32)


# ------------------------------------------------------------------ shells
def scordelis_lo(n=32):
    import gfem
    R, Lh, phi0 = 25.0, 25.0, np.radians(40)
    xs, ph = np.linspace(0, Lh, n + 1), np.linspace(0, phi0, n + 1)
    X = np.array([[x, R * np.sin(p), R * np.cos(p)] for x in xs for p in ph])
    nid = lambda i, j: i * (n + 1) + j
    c = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for i in range(n) for j in range(n)])
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(4.32e8, 0.0), 0.25)
    sx = np.nonzero(X[:, 0] < 1e-9)[0]
    dia = np.nonzero(X[:, 0] > Lh - 1e-9)[0]
    cr = np.nonzero(np.abs(X[:, 1]) < 1e-9)[0]
    bcs = [(sx, 0, 0.), (sx, 4, 0.), (sx, 5, 0.), (dia, 1, 0.), (dia, 2, 0.), (cr, 1, 0.), (cr, 3, 0.), (cr, 5, 0.)]
    f = np.zeros(m.ndof)
    for row in c:                                         # self weight 90 per unit area
        P = X[row]
        area = 0.5 * np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[1]))
        f[np.asarray(row) * 3 + 2] -= 90 * area / 4
    U, _ = _solve_static(m, gfem.Step(bcs=bcs, dloads=[(f,)]))
    return [_result("Scordelis-Lo roof", "Shell", "midside vertical deflection [ft]", -U[nid(0, n), 2], 0.3024,
                    "MacNeal & Harder (1985)", f"{n}x{n}", "S4 (MITC4)",
                    published=dict(code="Altair OptiStruct (QUAD4, finest reported mesh)", ratio=1.013))]


def pinched_cylinder(n=16):
    """Cylinder with rigid end diaphragms pinched by two radial unit loads (1/8 model)."""
    import gfem
    R, L, t = 300.0, 600.0, 3.0
    xs, ph = np.linspace(0, L / 2, n + 1), np.linspace(0, np.pi / 2, n + 1)
    X = np.array([[x, R * np.sin(p), R * np.cos(p)] for x in xs for p in ph])
    nid = lambda i, j: i * (n + 1) + j
    c = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for i in range(n) for j in range(n)])
    m = gfem.Model(X)
    m.add_shell(c, gfem.LinearElastic(3e6, 0.3), t)
    tol = 1e-6
    mid = np.nonzero(X[:, 0] < tol)[0]                       # symmetry x = 0
    dia = np.nonzero(X[:, 0] > L / 2 - tol)[0]               # rigid diaphragm
    sy = np.nonzero(np.abs(X[:, 1]) < tol)[0]                # symmetry y = 0 (through the load)
    sz = np.nonzero(np.abs(X[:, 2]) < tol)[0]                # symmetry z = 0
    bcs = [(mid, 0, 0.), (mid, 4, 0.), (mid, 5, 0.), (sy, 1, 0.), (sy, 3, 0.), (sy, 5, 0.),
           (sz, 2, 0.), (sz, 3, 0.), (sz, 4, 0.), (dia, 1, 0.), (dia, 2, 0.), (dia, 3, 0.)]
    U, _ = _solve_static(m, gfem.Step(bcs=bcs, loads=[([nid(0, 0)], 2, -0.25)]))
    sofistik = {16: 0.9701, 8: 0.8214, 4: 0.4525}.get(n)
    return [_result("Pinched cylinder with rigid diaphragms", "Shell", "radial deflection under load P = 1",
                    -U[nid(0, 0), 2], 1.8248e-5, "MacNeal & Harder (1985); Belytschko et al. (1985)",
                    f"{n}x{n} (1/8)", "S4 (MITC4)",
                    published=dict(code=f"SOFiSTiK ASE (conforming quad, {n}x{n})", ratio=sofistik) if sofistik else None)]


def pinched_cylinder_fine():
    return pinched_cylinder(48)


# ------------------------------------------------------------------ columns / beams
def euler_column_beam(n=20):
    import gfem
    L, b = 400.0, 20.0
    X, c = _line([0, 0, 0], [0, 0, L], n)
    m = gfem.Model(X)
    m.add_beam(c, gfem.LinearElastic(E_S, NU_S), ("RECT", (b, b)), n1=[1, 0, 0])
    r = gfem.buckling(m, gfem.Step(kind="buckle", bcs=[([0], d, 0.) for d in range(6)], loads=[([n], 2, -1.0)], nmodes=2))
    Pcr = np.pi ** 2 * E_S * b ** 4 / 12 / (4 * L ** 2)
    return [_result("Euler column, fixed-free (beam model)", "Column", "critical load P_cr [N]", r["load_factors"][0],
                    Pcr, "Timoshenko & Gere (Euler, K = 2)", f"{n} elements", "B31 (Simo-Reissner)")]


def euler_column_solid(nz=40):
    import gfem
    from . import mesh, elements as EL
    Lc, h = 20.0, 1.0
    X, c = mesh.hex8_to_hex20(*mesh.box_hex(h, h, Lc, 2, 2, nz))
    m = gfem.Model(X)
    m.add_block(c, EL.HEX20R, gfem.LinearElastic(E_S, NU_S))
    base = mesh.nodes_where(X, lambda x, y, z: z < 1e-9)
    top = mesh.nodes_where(X, lambda x, y, z: z > Lc - 1e-9)
    r = gfem.buckling(m, gfem.Step(kind="buckle", bcs=[(base, d, 0.0) for d in range(3)],
                                   loads=[(top, 2, -1.0 / len(top))], nmodes=2))
    Pcr = np.pi ** 2 * E_S * h ** 4 / 12 / (4 * Lc ** 2)
    return [_result("Euler column, fixed-free (solid model)", "Column", "critical load P_cr [N]", r["load_factors"][0],
                    Pcr, "Timoshenko & Gere (Euler, K = 2)", f"2x2x{nz}", "C3D20R")]


def elastica_postbuckling(n=20):
    import gfem
    from scipy.special import ellipk
    from scipy.optimize import brentq
    L = 400.0
    X, c = _line([0, 0, 0], [0, 0, L], n)
    m = gfem.Model(X)
    m.add_beam(c, gfem.StVenantKirchhoff(E_S, NU_S), ("RECT", (20., 20.)), n1=[1, 0, 0])
    st = gfem.Step(bcs=[([0], d, 0.) for d in range(6)], loads=[([n], 2, -1.0)])
    r = gfem.postbuckling(m, st, modes=(1,), scale=0.2, riks=dict(max_inc=30, lpf_max=1.6 * 41135))
    ratio = r["lpf"] / r["load_factors"][0]
    p = brentq(lambda p: (2 * ellipk(p * p) / np.pi) ** 2 - ratio, 1e-6, 0.999999)
    U = np.asarray(r["u"]).reshape(-1, 3)
    lateral = np.hypot(U[n, 0], U[n, 1])
    exact = 2 * p / ellipk(p * p) * L
    return [_result("Elastica post-buckling, fixed-free column", "Column",
                    f"tip deflection at P/P_cr = {ratio:.2f} [mm]", lateral, exact,
                    "Timoshenko & Gere (elastica, elliptic integrals)", f"{n} elements", "B31, Riks")]


def cantilever_frequency_beam(n=20):
    import gfem
    L, b, h, rho = 100.0, 10.0, 1.0, 7.85e-9
    X, c = _line([0, 0, 0], [L, 0, 0], n)
    m = gfem.Model(X)
    m.add_beam(c, gfem.LinearElastic(E_S, NU_S, density=rho), ("RECT", (b, h)), n1=[0, 1, 0])
    res = gfem.modal(m, gfem.Step(kind="frequency", bcs=[([0], d, 0.0) for d in range(6)], nmodes=2))
    I = b * h ** 3 / 12
    f1 = 1.8751040687 ** 2 / (2 * np.pi * L ** 2) * np.sqrt(E_S * I / (rho * b * h))
    return [_result("Cantilever beam, 1st bending frequency", "Column", "f1 [Hz]", res["freq"][0], f1,
                    "Euler-Bernoulli beam theory", f"{n} elements", "B31 (Simo-Reissner)")]


# ------------------------------------------------------------------ solids
def cantilever_solid(nx=20):
    import gfem
    from . import mesh, elements as EL
    L, h, P = 10.0, 1.0, 1.0
    X, c = mesh.hex8_to_hex20(*mesh.box_hex(L, h, h, nx, 2, 2))
    m = gfem.Model(X)
    m.add_block(c, EL.HEX20R, gfem.LinearElastic(E_S, NU_S))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    tip = mesh.nodes_where(X, lambda x, y, z: x > L - 1e-9)
    U, _ = _solve_static(m, gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)], loads=[(tip, 1, -P / len(tip))]))
    I = h ** 4 / 12
    ref = P * L ** 3 / (3 * E_S * I) + P * L / (5 / 6 * E_S / (2 * (1 + NU_S)) * h * h)
    return [_result("Cantilever, tip shear load (solid)", "Solid", "tip deflection [mm]", -U[tip, 1].mean(), ref,
                    "Timoshenko beam theory (bending + shear)", f"{nx}x2x2", "C3D20R")]


def lame_cylinder(nr=4, nt=64):
    import gfem
    from . import mesh, elements as EL
    from .surfaces import sub_surface
    a, b, p, E, nu = 1.0, 2.0, 100.0, 210e3, 0.3
    X, c = mesh.hex8_to_hex20(*mesh.cylinder_hex(b, 0.2, nr, nt, 1, Ri=a))
    m = gfem.Model(X)
    m.add_block(c, EL.HEX20, gfem.LinearElastic(E, nu))
    r = np.hypot(X[:, 0], X[:, 1])
    inner = sub_surface(m.skin(), set(np.nonzero(np.abs(r - a) < 1e-6)[0].tolist()))
    sel = lambda f: np.nonzero(f(X[:, 0], X[:, 1], X[:, 2]))[0]
    bcs = [(np.arange(len(X)), 2, 0.0), (sel(lambda x, y, z: (np.abs(y) < 1e-9) & (x > 0)), 1, 0.0),
           (sel(lambda x, y, z: (np.abs(x) < 1e-9) & (y > 0)), 0, 0.0)]
    U, _ = _solve_static(m, gfem.Step(bcs=bcs, pressures=[(inner, p)]))
    ia = np.nonzero(np.abs(r - a) < 1e-6)[0]
    ur = np.mean((U[ia, 0] * X[ia, 0] + U[ia, 1] * X[ia, 1]) / a)
    exact = (1 + nu) * p * a * a / (E * (b * b - a * a)) * ((1 - 2 * nu) * a + b * b / a)
    return [_result("Lame thick cylinder, internal pressure (plane strain)", "Solid", "inner radial displacement",
                    ur, exact, "Lame (elasticity solution)", f"{nr}x{nt} (radial x hoop)", "C3D20")]


CASES = [plate_ss_uniform, plate_ss_point, plate_clamped_uniform, plate_buckling_ss, plate_modal_ss, nafems_fv12,
         nafems_fv12_fine, scordelis_lo, pinched_cylinder, pinched_cylinder_fine, euler_column_beam,
         euler_column_solid, elastica_postbuckling, cantilever_frequency_beam, cantilever_solid, lame_cylinder]


def run_all(cases=None, log=print):
    out = []
    for fn in cases or CASES:
        t0 = time.perf_counter()
        rs = fn()
        dt = time.perf_counter() - t0
        for r in rs:
            r["seconds"] = dt / len(rs)
            out.append(r)
            if log:
                log(f"  {r['case'][:52]:52s} {r['quantity'][:34]:34s} {r['value']:12.6g} ref {r['reference']:12.6g}"
                    f"  {r['error_pct']:+7.3f} %")
    return out


def markdown_table(results):
    lines = ["| Category | Benchmark | Quantity | Reference | EXFEM | Error | Published FEA (same benchmark) |",
             "|---|---|---|---:|---:|---:|---|"]
    for r in results:
        pub = r.get("published")
        ptxt = "—"
        if pub and pub.get("ratio") is not None:
            ptxt = f"{pub['code']}: {(pub['ratio'] - 1) * 100:+.2f} %"
        lines.append(f"| {r['category']} | {r['case']} <br><sub>{r['element']}, {r['mesh']} · {r['source']}</sub> | "
                     f"{r['quantity']} | {r['reference']:.5g} | {r['value']:.5g} | **{r['error_pct']:+.2f} %** | {ptxt} |")
    errs = np.abs([r["error_pct"] for r in results])
    lines.append("")
    lines.append(f"<sub>{len(results)} results from {len({r['case'] for r in results})} benchmarks: "
                 f"median |error| {np.median(errs):.2f} %, mean |error| {errs.mean():.2f} %, max |error| {errs.max():.2f} %. "
                 f"Regenerate with <code>python -m gfem.validation --readme README.md</code>.</sub>")
    return "\n".join(lines)


def update_readme(path, text, start="<!-- VALIDATION:START -->", end="<!-- VALIDATION:END -->"):
    with open(path, encoding="utf-8") as f:
        s = f.read()
    i, j = s.find(start), s.find(end)
    if i < 0 or j < 0:
        raise ValueError(f"markers {start} / {end} not found in {path}")
    s = s[:i + len(start)] + "\n" + text + "\n" + s[j:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)


def main(argv=None):
    import argparse
    import json
    import jax
    ap = argparse.ArgumentParser(prog="gfem validate", description="verification against published solutions")
    ap.add_argument("--json")
    ap.add_argument("--readme")
    ap.add_argument("--only", nargs="*", help="case function names")
    a = ap.parse_args(argv)
    cases = [c for c in CASES if not a.only or c.__name__ in a.only]
    print(f"EXFEM verification on {jax.default_backend()} ({jax.devices()[0]})")
    res = run_all(cases)
    md = markdown_table(res)
    print()
    print(md)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(dict(backend=jax.default_backend(), device=str(jax.devices()[0]), results=res), f, indent=1)
    if a.readme:
        update_readme(a.readme, md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
