"""Linear algebra back-ends.

* `pcg`      : preconditioned conjugate gradients written with lax.while_loop (runs on device,
               returns iteration count and residual for monitoring).
* `AMG`      : smoothed-aggregation algebraic multigrid. The hierarchy is set up once on the host
               (PyAMG, rigid-body near-null space, 3x3 nodal blocks) and the V-cycle is executed on
               the device (CSR mat-vecs as gather + segment_sum, Chebyshev-accelerated Jacobi
               smoothing, dense Cholesky on the coarsest grid). The tangent itself stays
               matrix-free; the hierarchy is frozen and reused across Newton iterations and
               increments ("frozen AMG"), and rebuilt only when PCG iteration counts degrade.
* `Direct`   : sparse direct factorisation (SuperLU / UMFPACK on the host) for small or very
               ill-conditioned problems.
"""
import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.linalg  # noqa: F401


# ------------------------------------------------------------------ PCG
def pcg(A, b, M=None, x0=None, tol=1e-8, maxiter=2000):
    M = M or (lambda r: r)
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b - A(x)
    z = M(r)
    p = z
    rz = jnp.vdot(r, z)
    bn2 = jnp.maximum(jnp.vdot(b, b), 1e-300)
    tol2 = tol * tol * bn2

    def cond(c):
        return (c[6] > tol2) & (c[5] < maxiter)

    def body(c):
        x, r, z, p, rz, k, _ = c
        Ap = A(p)
        alpha = rz / jnp.vdot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rr = jnp.vdot(r, r)                     # fused with the update (no extra pass for the test)
        z = M(r)
        rz_new = jnp.vdot(r, z)
        p = z + (rz_new / rz) * p
        return x, r, z, p, rz_new, k + 1, rr

    x, r, z, p, rz, k, rr = jax.lax.while_loop(cond, body, (x, r, z, p, rz, 0, jnp.vdot(r, r)))
    return x, k, jnp.sqrt(rr / bn2)


def block_pcg(A, B, M=None, tol=1e-8, maxiter=2000):
    """PCG for many right-hand sides at once: B (n, m), A and M act on (n, m) blocks.

    Every column has its own CG coefficients (mathematically identical to m independent PCG
    runs), but the operator and preconditioner are applied to the whole block: element
    tangents become batched GEMMs and AMG levels sparse-times-dense products, instead of m
    separate (vmapped) mat-vecs and gathers. Converged columns are frozen (zero step)."""
    M = M or (lambda R: R)
    X = jnp.zeros_like(B)
    R = B
    Z = M(R)
    P = Z
    rz = jnp.sum(R * Z, axis=0)
    bn2 = jnp.maximum(jnp.sum(B * B, axis=0), 1e-300)
    tol2 = tol * tol * bn2

    def cond(c):
        return jnp.any(c[6] > tol2) & (c[5] < maxiter)

    def body(c):
        X, R, Z, P, rz, k, rr = c
        act = rr > tol2
        AP = A(P)
        pap = jnp.sum(P * AP, axis=0)
        alpha = jnp.where(act, rz / jnp.where(act, pap, 1.0), 0.0)
        X = X + alpha * P
        R = R - alpha * AP
        rr = jnp.sum(R * R, axis=0)
        Z = M(R)
        rz_new = jnp.sum(R * Z, axis=0)
        beta = jnp.where(act, rz_new / jnp.where(act, rz, 1.0), 0.0)
        P = jnp.where(act, Z + beta * P, P)
        return X, R, Z, P, jnp.where(act, rz_new, rz), k + 1, rr

    X, R, Z, P, rz, k, rr = jax.lax.while_loop(cond, body, (X, R, Z, P, rz, 0, jnp.sum(R * R, axis=0)))
    return X, k, jnp.sqrt(rr / bn2)


# ------------------------------------------------------------------ CSR helpers
def csr_to_device(A, ell_max_ratio=2.0):
    """Device sparse matrix. Rows of similar length are stored padded (ELL): the product is
    then a pure gather + row sum - no atomic scatter-adds on the GPU and perfectly regular
    memory access. Matrices with a few very long rows keep the CSR/segment-sum form."""
    A = A.tocsr()
    A.sort_indices()
    cnt = np.diff(A.indptr)
    n = A.shape[0]
    w = int(cnt.max()) if n else 0
    if n and w <= ell_max_ratio * max(cnt.mean(), 1.0):
        pos = np.arange(A.nnz) - np.repeat(A.indptr[:-1], cnt)
        rows = np.repeat(np.arange(n), cnt)
        cols = np.zeros((n, w), np.int32)
        data = np.zeros((n, w), A.data.dtype)
        cols[rows, pos] = A.indices
        data[rows, pos] = A.data
        return dict(ell_data=jnp.asarray(data), ell_cols=jnp.asarray(cols), n=n)
    rows = np.repeat(np.arange(n), cnt)
    return dict(data=jnp.asarray(A.data), cols=jnp.asarray(A.indices.astype(np.int32)),
                rows=jnp.asarray(rows.astype(np.int32)), n=n)


def _bcast(d, x):
    """Per-row vector d (n,) shaped to multiply x of shape (n,) or (n, m)."""
    return d if x.ndim == 1 else d.reshape(d.shape + (1,) * (x.ndim - 1))


def csr_mv(M, x, n):
    """Sparse matrix times a vector (n,) or a block of vectors (n, m) (rows gathered contiguously)."""
    if "ell_data" in M:                       # atomic-free gather + reduce
        d = M["ell_data"] if x.ndim == 1 else M["ell_data"][..., None]
        return jnp.sum(d * x[M["ell_cols"]], axis=1)
    d = M["data"] if x.ndim == 1 else M["data"][:, None]
    return jax.ops.segment_sum(d * x[M["cols"]], M["rows"], num_segments=n,
                               indices_are_sorted=True)


def rigid_body_modes(X, rot_mask=None):
    """Near-null space for elasticity; rotation rows (shells/beams) get unit rotations."""
    X = np.asarray(X)
    n = len(X)
    t = np.ones(n) if rot_mask is None else (~np.asarray(rot_mask)).astype(float)
    c = (X - X[t > 0].mean(0)) * t[:, None]
    B = np.zeros((3 * n, 6))
    for i in range(3):
        B[i::3, i] = t
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    if rot_mask is not None:
        r = 1.0 - t
        B[2::3, 3] += r          # rotation about z
        B[0::3, 4] += r          # rotation about x
        B[1::3, 5] += r          # rotation about y
    return B


# ------------------------------------------------------------------ AMG
class AMG:
    def __init__(self, A, X=None, max_coarse=300, degree=2, presmooth=1, rot_mask=None):
        import pyamg
        import scipy.sparse as sp
        A = A.tocsr()
        n = A.shape[0]
        B = rigid_body_modes(X, rot_mask) if X is not None and n == 3 * len(X) else np.ones((n, 1))
        if B.shape[1] == 6:
            Ab = sp.bsr_matrix(A, blocksize=(3, 3))
        else:
            Ab = A
        self.ml = pyamg.smoothed_aggregation_solver(
            Ab, B=B, strength=("symmetric", {"theta": 0.0}),
            smooth=("jacobi", {"omega": 4.0 / 3.0, "weighting": "local"}),
            max_coarse=max_coarse, keep=False, improve_candidates=None)
        self.levels = []
        for lv in self.ml.levels[:-1]:
            Al = lv.A.tocsr()
            d = Al.diagonal()
            dinv = np.where(np.abs(d) > 0, 1.0 / np.where(d == 0, 1, d), 0.0)
            rho = self._rho(Al, dinv)
            self.levels.append(dict(A=csr_to_device(Al), dinv=jnp.asarray(dinv), rho=float(rho),
                                    P=csr_to_device(lv.P.tocsr()), R=csr_to_device(lv.P.T.tocsr()),
                                    n=Al.shape[0], nc=lv.P.shape[1]))
        Ac = self.ml.levels[-1].A.toarray()
        Ac = 0.5 * (Ac + Ac.T)
        try:
            Lc = np.linalg.cholesky(Ac + 1e-13 * np.abs(Ac).max() * np.eye(len(Ac)))
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(Ac)
            Lc = np.linalg.cholesky(V @ np.diag(np.maximum(w, 1e-12 * w.max())) @ V.T)
        self.coarse = jnp.asarray(Lc)            # coarse solve by two triangular solves
        self.degree, self.presmooth = degree, presmooth
        self.complexity = float(self.ml.operator_complexity())
        self.nlevels = len(self.ml.levels)

    @staticmethod
    def _rho(A, dinv, it=15):
        x = np.random.default_rng(0).standard_normal(A.shape[0])
        lam = 1.0
        for _ in range(it):
            y = dinv * (A @ x)
            lam = np.linalg.norm(y) / max(np.linalg.norm(x), 1e-300)
            x = y / max(np.linalg.norm(y), 1e-300)
        return 1.1 * lam

    def info(self):
        sizes = [lv.A.shape[0] for lv in self.ml.levels]
        return f"AMG levels={self.nlevels} sizes={sizes} op.complexity={self.complexity:.2f}"

    def params(self):
        # the smoother bounds (rho) are runtime values, not trace constants: a rebuilt hierarchy
        # of the same shape (new Newton tangent, next step, next run) reuses the compiled
        # PCG/V-cycle program - in memory and from the persistent XLA cache
        return dict(levels=[dict({k: v for k, v in lv.items() if k in ("A", "dinv", "P", "R")},
                                 rho=jnp.asarray(lv["rho"])) for lv in self.levels], coarse=self.coarse)

    def signature(self):
        """Structure of the hierarchy (everything `make()` bakes into a trace)."""
        def sh(M):
            return tuple(sorted((k, tuple(v.shape)) for k, v in M.items() if hasattr(v, "shape")))
        return (self.degree, self.presmooth, tuple((lv["n"], lv["nc"], sh(lv["A"]), sh(lv["P"]), sh(lv["R"]))
                                                   for lv in self.levels), tuple(self.coarse.shape))

    def make(self):
        """Return a pure function precond(params, r) suitable for jit."""
        meta = [(lv["n"], lv["nc"]) for lv in self.levels]
        deg = self.degree

        def cheb(Amv, dinv, rho, x, b):
            # Chebyshev smoother on D^-1 A over [rho/30, rho]; b may be a block (n, m)
            dinv = _bcast(dinv, b)
            lmax, lmin = rho, rho / 30.0
            theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
            sigma = theta / delta
            rh = 1.0 / sigma
            r = dinv * (b - Amv(x))
            d = r / theta
            for _ in range(deg):
                x = x + d
                r = r - dinv * Amv(d)
                rh_new = 1.0 / (2 * sigma - rh)
                d = rh_new * rh * d + 2 * rh_new / delta * r
                rh = rh_new
            return x + d

        def vcycle(p, lvl, b, A0=None, dinv0=None):
            if lvl == len(meta):
                L = p["coarse"]
                y = jax.scipy.linalg.solve_triangular(L, b, lower=True)
                return jax.scipy.linalg.solve_triangular(L.T, y, lower=False)
            n, nc = meta[lvl]
            L = p["levels"][lvl]
            rho = L["rho"]
            if lvl == 0 and A0 is not None:          # current (matrix-free) fine operator
                Amv, dinv = A0, dinv0
            else:
                Amv, dinv = (lambda v, A=L["A"], n=n: csr_mv(A, v, n)), L["dinv"]
            x = cheb(Amv, dinv, rho, jnp.zeros_like(b), b)
            r = b - Amv(x)
            xc = vcycle(p, lvl + 1, csr_mv(L["R"], r, nc))
            x = x + csr_mv(L["P"], xc, n)
            return cheb(Amv, dinv, rho, x, b)

        self.vcycle = vcycle
        return lambda p, r, A0=None, dinv0=None: vcycle(p, 0, r, A0, dinv0)


# ------------------------------------------------------------------ direct
_PARDISO_OK = None


def pardiso_available():
    """True when Intel MKL PARDISO is usable through the optional `pypardiso` package
    (`pip install pypardiso`, x86-64 Linux / Windows / macOS-Intel)."""
    global _PARDISO_OK
    if _PARDISO_OK is None:
        try:
            import os
            import pypardiso
            if not os.environ.get("PYPARDISO_MKL_RT"):
                lib = _find_mkl_rt()
                if lib:
                    os.environ["PYPARDISO_MKL_RT"] = lib
            ps = pypardiso.PyPardisoSolver()     # locates and loads mkl_rt
            # pypardiso searches sys.prefix recursively on every construction (~0.4 s);
            # pin the library found once so later solvers load it directly
            name = getattr(ps.libmkl, "_name", None)
            if name and os.path.isfile(name):
                os.environ.setdefault("PYPARDISO_MKL_RT", name)
            _PARDISO_OK = True
        except Exception:  # noqa: BLE001
            _PARDISO_OK = False
    return _PARDISO_OK


def _find_mkl_rt():
    """mkl_rt in the standard wheel locations (pypardiso otherwise globs sys.prefix recursively,
    ~1 s on the first solver of every process)."""
    import glob
    import os
    import site
    import sys
    bases = [sys.prefix, getattr(site, "USER_BASE", None), "/usr/local", "/usr"]
    pats = []
    for b in filter(None, bases):
        pats += [os.path.join(b, "lib", "libmkl_rt.so*"), os.path.join(b, "lib", "libmkl_rt*.dylib"),
                 os.path.join(b, "Library", "bin", "mkl_rt*.dll"), os.path.join(b, "lib64", "libmkl_rt.so*")]
    for pat in pats:
        hits = sorted(glob.glob(pat), key=len)
        if hits:
            return hits[0]
    return None


def is_symmetric(A, rtol=1e-10):
    """Numerical symmetry test of a sparse matrix (one transpose-subtract, O(nnz))."""
    A = A.tocsr()
    D = (A - A.T).tocsr()
    amax = abs(A).max() if A.nnz else 0.0
    return (abs(D).max() if D.nnz else 0.0) <= rtol * max(amax, 1e-300)


class Direct:
    """Sparse direct factorisation, fastest available back-end first:

    * ``pardiso``: Intel MKL PARDISO (optional ``pypardiso``) - multithreaded supernodal solver
      with METIS ordering; symmetric matrices use LDL^T with Bunch-Kaufman pivoting
      (mtype -2, upper triangle only), others LU (mtype 11). 5-15x faster than SuperLU on
      typical 20k-dof FE stiffness matrices.
    * ``superlu`` (SciPy, always available): symmetric matrices use the minimum-degree ordering
      of A^T + A in SymmetricMode with a small diagonal pivot threshold - about half the fill-in
      and 1.5-2x faster than the COLAMD default; COLAMD for unsymmetric matrices (friction).

    Select with ``backend=`` or the environment variable ``GFEM_DIRECT=pardiso|superlu``.
    """

    def __init__(self, A, backend=None, symmetric=None):
        import os
        A = A.tocsr()
        A.sort_indices()
        self.n = A.shape[0]
        self.symmetric = is_symmetric(A) if symmetric is None else bool(symmetric)
        backend = (backend or os.environ.get("GFEM_DIRECT", "auto")).lower()
        self.backend = None
        if backend in ("auto", "pardiso") and pardiso_available():
            try:
                self._factor_pardiso(A)
            except Exception:  # noqa: BLE001  (e.g. singular / MKL error): fall back to SuperLU
                self.backend = None
        if self.backend is None:
            self._factor_superlu(A)

    def _factor_pardiso(self, A):
        import pypardiso
        import scipy.sparse as sp
        # symmetric types need every diagonal entry stored; otherwise use the general LU
        sym = self.symmetric and bool(np.all(A.diagonal() != 0))
        self._ps = pypardiso.PyPardisoSolver(mtype=-2 if sym else 11)
        M = sp.triu(A, format="csr") if sym else A
        M.sort_indices()
        self._ps.factorize(M)
        self._M, self._A = M, A
        self.backend = "pardiso"

    def _factor_superlu(self, A):
        import scipy.sparse.linalg as spla
        Ac = A.tocsc()
        try:
            if self.symmetric:
                self.lu = spla.splu(Ac, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                                    options=dict(SymmetricMode=True))
            else:
                self.lu = spla.splu(Ac, permc_spec="COLAMD")
            self._solve = self.lu.solve
        except RuntimeError:
            self._solve = spla.factorized(Ac)
        self.backend = "superlu"

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64)
        if self.backend == "pardiso":
            x = self._ps.solve(self._M, b)
            # safeguard (one mat-vec): perturbed pivots of a nearly singular matrix -> SuperLU
            bn = np.linalg.norm(b)
            if bn > 0 and not (np.linalg.norm(self._A @ x - b) <= 1e-8 * bn):
                A = self._A
                self.free()
                self._factor_superlu(A)
                return self._solve(b)
            return x
        return self._solve(b)

    def free(self):
        ps = getattr(self, "_ps", None)
        if ps is not None:
            try:
                ps.free_memory(everything=True)
            except Exception:  # noqa: BLE001
                pass
            self._ps = None

    def __del__(self):
        self.free()


def bc_matrix(A, free):
    """D A D + (I - D) for a 0/1 free mask (fixed dofs -> identity rows).

    Rows/columns of fixed dofs are dropped by masking the CSR values directly (no sparse
    matrix products) and removed from the structure, so they add no fill-in to factorisations."""
    import scipy.sparse as sp
    f = np.asarray(free, float)
    A = A.tocsr(copy=True)
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    A.data = A.data * (f[rows] * f[A.indices])
    A.eliminate_zeros()
    out = (A + sp.diags(1.0 - f, format="csr")).tocsr()
    out.sort_indices()
    return out
