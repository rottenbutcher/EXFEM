"""CPU vs GPU benchmark suite (steady-state timings of complete analyses and of the device kernels).

    python -m gfem.bench                           # current JAX backend, medium size
    python -m gfem.bench --size large --json gpu.json
    python -m gfem.bench --compare                 # runs the suite on CPU and on the GPU, prints speed-ups
    python -m gfem.bench --compare --readme README.md    # ... and rewrites the README table

`--compare` starts one subprocess per backend (JAX_PLATFORMS=cpu / cuda|rocm), so a single command on
a CUDA machine (Linux or WSL2 with `pip install "jax[cuda12]"`) produces the whole comparison.
Every workload is run once to compile (persistent XLA cache) and then timed: the numbers are the
steady-state cost of an analysis, which is what repeated design iterations (AI agent loops) pay.
"""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

SIZES = {   # elements across the section (see the workload builders)
    "small": dict(kernel=12, static=4, modal=4, cases=4, explicit=8, ncase=16),
    "medium": dict(kernel=30, static=8, modal=6, cases=6, explicit=20, ncase=64),
    "large": dict(kernel=60, static=16, modal=12, cases=10, explicit=40, ncase=256),
}


def _block(x):
    import jax
    jax.block_until_ready(x)
    return x


def _timeit(fn, repeat=2):
    _block(fn())                                    # compile / warm caches
    best = np.inf
    for _ in range(repeat):
        t = time.perf_counter()
        _block(fn())
        best = min(best, time.perf_counter() - t)
    return best


def _cantilever(n, et="HEX20R"):
    import gfem
    from gfem import mesh, elements as EL
    X, c = mesh.box_hex(10.0 * n, n, n, 10 * n, n, n)
    if et == "HEX20R":
        X, c = mesh.hex8_to_hex20(X, c)
    m = gfem.Model(X)
    m.add_block(c, getattr(EL, et), gfem.LinearElastic(210e3, 0.3, density=7.85e-9))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    tip = mesh.nodes_where(X, lambda x, y, z: x > 10.0 * n - 1e-9)
    return m, fix, tip


# ------------------------------------------------------------------ workloads
def w_kernels(n):
    """Element kernels of a J2-plastic F-bar C3D8 cube (n^3 elements)."""
    import jax
    import gfem
    from gfem import mesh
    X, c = mesh.box_hex(n, n, n, n, n, n)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8, gfem.J2Plasticity(210e3, 0.3, [[250, 0], [400, 0.2]]))
    s = m.init_state()
    u = jax.random.normal(jax.random.PRNGKey(0), (m.ndof,)) * 2e-3
    f = jax.jit(lambda u: m.internal_force(u, s)[0])
    k = jax.jit(lambda u: m.element_stiffness(u, s))
    Kes = k(u)
    mv = jax.jit(lambda v: m.matvec(Kes, v))
    return dict(ndof=m.ndof, elements=m.nelem, results={
        "internal force (J2, F-bar)": _timeit(lambda: f(u), 3),
        "element tangents (J2, F-bar)": _timeit(lambda: k(u), 3),
        "EbE K*v": _timeit(lambda: mv(u), 10)})


def w_static(n):
    """Linear static C3D20R cantilever, AMG-PCG (host AMG setup + device PCG), end to end."""
    import gfem
    m, fix, tip = _cantilever(n)
    st = gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)], loads=[(tip, 1, -1000.0 / len(tip))])

    def run():
        return gfem.StaticSolver(m, verbose=False, linear_solver="amg").solve(st)[0]
    return dict(ndof=m.ndof, elements=m.nelem, results={"static, AMG-PCG (end to end)": _timeit(run, 1)})


def w_static_direct(n):
    """Linear static C3D20R cantilever with the sparse direct solver (host), end to end."""
    import gfem
    m, fix, tip = _cantilever(n)
    st = gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)], loads=[(tip, 1, -1000.0 / len(tip))])

    def run():
        return gfem.StaticSolver(m, verbose=False, linear_solver="direct").solve(st)[0]
    return dict(ndof=m.ndof, elements=m.nelem, results={"static, sparse direct (end to end)": _timeit(run, 1)})


def w_modal(n):
    """10 modes of a C3D20R cantilever, block LOBPCG + AMG on the device."""
    import gfem
    m, fix, tip = _cantilever(n)
    st = gfem.Step(kind="frequency", bcs=[(fix, d, 0.0) for d in range(3)], nmodes=10, eigensolver="lobpcg")
    return dict(ndof=m.ndof, elements=m.nelem, results={"modal, 10 modes LOBPCG": _timeit(
        lambda: gfem.modal(m, st)["modes"], 1)})


def w_cases(n, ncase):
    """Many load cases in one batched (vmapped) PCG."""
    import gfem
    from gfem.optimize import multi_load_cases
    m, fix, tip = _cantilever(n)
    F = np.zeros((ncase, m.ndof))
    ang = np.linspace(0, 2 * np.pi, ncase, endpoint=False)
    F[:, tip * 3 + 1] = np.cos(ang)[:, None] / len(tip)
    F[:, tip * 3 + 2] = np.sin(ang)[:, None] / len(tip)
    st = gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)])
    return dict(ndof=m.ndof, elements=m.nelem, results={f"{ncase} load cases, batched PCG": _timeit(
        lambda: multi_load_cases(m, st, F), 1)})


def w_explicit(n, nsteps=2000):
    """Explicit dynamics, C3D8 bar, `nsteps` central-difference steps in lax.scan."""
    import gfem
    from gfem import mesh
    L = 10.0
    X, c = mesh.box_hex(L, 1.0, 1.0, 10 * n // 2, max(n // 4, 1), max(n // 4, 1))
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8_PLAIN, gfem.LinearElastic(210e3, 0.3, density=7.85e-9))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    tip = mesh.nodes_where(X, lambda x, y, z: x > L - 1e-9)
    T = nsteps * 0.8 * m.stable_dt()
    st = gfem.Step(kind="explicit", time_period=T, bcs=[(fix, d, 0.0) for d in range(3)],
                   loads=[(tip, 1, -1.0 / len(tip))], frames=4)
    return dict(ndof=m.ndof, elements=m.nelem, results={f"explicit, {nsteps} steps": _timeit(
        lambda: gfem.ExplicitSolver(m, verbose=False).solve(st)[0], 1)})


def _cpu_name():
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip() or platform.processor()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


def _device_name():
    import jax
    d = jax.devices()[0]
    return getattr(d, "device_kind", None) or str(d)


def run_suite(size="medium", only=None, log=print):
    import jax
    sz = SIZES[size]
    plan = [("kernels", lambda: w_kernels(sz["kernel"])),
            ("static", lambda: w_static(sz["static"])),
            ("static_direct", lambda: w_static_direct(sz["static"] // 2)),
            ("modal", lambda: w_modal(sz["modal"])),
            ("cases", lambda: w_cases(sz["cases"], sz["ncase"])),
            ("explicit", lambda: w_explicit(sz["explicit"]))]
    out = dict(backend=jax.default_backend(), device=_device_name(), size=size,
               host=platform.node(), cpu=f"{_cpu_name()} ({os.cpu_count()} threads)",
               jax=jax.__version__, rows=[])
    for name, fn in plan:
        if only and name not in only:
            continue
        r = fn()
        for label, sec in r["results"].items():
            row = dict(workload=name, label=label, ndof=r["ndof"], elements=r["elements"], seconds=float(sec))
            out["rows"].append(row)
            if log:
                log(f"  {label:40s} {r['ndof']:>10,d} dof   {sec:9.3f} s")
    return out


# ------------------------------------------------------------------ CPU vs GPU
def _subprocess(platform_name, size, only):
    env = dict(os.environ, JAX_PLATFORMS=platform_name)
    cmd = [sys.executable, "-m", "gfem.bench", "--size", size, "--json", "-"] + (["--only", *only] if only else [])
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{platform_name} run failed:\n{p.stderr[-2000:]}")
    return json.loads(p.stdout.split("<<JSON>>", 1)[1])


def compare(size="medium", only=None, gpu=None):
    gpu = gpu or os.environ.get("GFEM_GPU_PLATFORM", "cuda")
    print(f"CPU run ({size}) ...", flush=True)
    cpu = _subprocess("cpu", size, only)
    print(f"GPU run ({gpu}, {size}) ...", flush=True)
    dev = _subprocess(gpu, size, only)
    return cpu, dev


def markdown_compare(cpu, dev):
    lines = ["| Workload | dof | CPU [s] | GPU [s] | Speed-up |", "|---|---:|---:|---:|---:|"]
    d = {r["label"]: r for r in dev["rows"]}
    for r in cpu["rows"]:
        g = d.get(r["label"])
        if g is None:
            continue
        lines.append(f"| {r['label']} | {r['ndof']:,} | {r['seconds']:.3f} | {g['seconds']:.3f} | "
                     f"**{r['seconds'] / max(g['seconds'], 1e-12):.1f}x** |")
    lines.append("")
    lines.append(f"<sub>CPU: {cpu['cpu']}; GPU: {dev['device']}; JAX {dev['jax']}; size "
                 f"'{dev['size']}'; steady-state times (after compilation). Regenerate with "
                 f"<code>gfem bench --compare --readme README.md</code>.</sub>")
    return "\n".join(lines)


def update_readme(path, text, start="<!-- BENCH:START -->", end="<!-- BENCH:END -->"):
    from .validation import update_readme as _u
    _u(path, text, start, end)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="gfem bench", description="CPU / GPU benchmark suite")
    ap.add_argument("--size", default="medium", choices=list(SIZES))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--json", help="write results ('-' = stdout, used by --compare)")
    ap.add_argument("--compare", action="store_true", help="run on CPU and GPU and report speed-ups")
    ap.add_argument("--gpu", default=None, help="GPU platform for --compare (cuda | rocm)")
    ap.add_argument("--readme", help="with --compare: rewrite the table between the BENCH markers")
    a = ap.parse_args(argv)
    if a.compare:
        cpu, dev = compare(a.size, a.only, a.gpu)
        md = markdown_compare(cpu, dev)
        print(md)
        if a.json and a.json != "-":
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(dict(cpu=cpu, gpu=dev), f, indent=1)
        if a.readme:
            update_readme(a.readme, md)
        return 0
    quiet = a.json == "-"
    import jax
    if not quiet:
        print(f"backend {jax.default_backend()}  devices {jax.devices()}")
    res = run_suite(a.size, a.only, log=None if quiet else print)
    if a.json == "-":
        print("<<JSON>>" + json.dumps(res))
    elif a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
