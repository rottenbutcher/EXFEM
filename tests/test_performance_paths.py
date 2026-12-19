"""The optimised code paths must reproduce the reference implementations they replace."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import scipy.sparse as sp

import gfem
from gfem import mesh, linalg, structural as S, materials as M
from gfem.model import ops_assemble, gather_matmat, ops_matmat
from gfem.smallmat import det3, inv3, inv_det3


def test_closed_form_3x3():
    A = jnp.eye(3) + 0.2 * jax.random.normal(jax.random.PRNGKey(0), (500, 3, 3))
    assert np.allclose(inv3(A), np.linalg.inv(np.asarray(A)), rtol=1e-12, atol=1e-12)
    assert np.allclose(det3(A), np.linalg.det(np.asarray(A)), rtol=1e-12)
    Ai, d = inv_det3(A)
    assert np.allclose(Ai, inv3(A)) and np.allclose(d, det3(A))


def _old_dgamma(mat, q_tr, a0, T):
    H3 = 3 * mat.mu + mat.Hk
    dsy = jax.grad(mat.sy)

    def body(_, dg):
        g = q_tr - H3 * dg - mat.sy(a0 + dg, T)
        return jnp.maximum(dg + g / (H3 + dsy(a0 + dg, T)), 0.0)
    return jax.lax.fori_loop(0, 25, body, 0.0)


@pytest.mark.parametrize("mat", [
    M.J2Plasticity(210e3, 0.3, [[250, 0], [300, 0.01], [380, 0.05], [420, 0.3]], Hk=2000.0),
    M.J2Plasticity(210e3, 0.3, johnson_cook=dict(A=300, B=500, n=0.3, m=1.0, Tmelt=1500, Ttrans=20)),
    M.J2FiniteStrain(70e3, 0.33, [[200, 0], [300, 0.1]])])
def test_j2_return_and_tangent_match_full_iteration(mat):
    """Converged Newton + one differentiated step == differentiating all 25 iterations."""
    rng = np.random.default_rng(3)
    new = mat._dgamma
    for _ in range(12):
        F = jnp.asarray(np.eye(3) + rng.normal(size=(3, 3)) * rng.choice([1e-4, 3e-3, 2e-2]))
        s = jnp.zeros(19).at[9].set(0.01 * rng.integers(0, 2))

        def P(F, old):
            mat._dgamma = (lambda q, a, t: _old_dgamma(mat, q, a, t)) if old else new
            return mat.pk1T(F, s, 300.0)[0]
        try:
            assert np.allclose(P(F, False), P(F, True), rtol=1e-11, atol=1e-9)
            assert np.allclose(jax.jacfwd(lambda f: P(f, False))(F), jax.jacfwd(lambda f: P(f, True))(F),
                               rtol=1e-10, atol=1e-6)
        finally:
            mat._dgamma = new


@pytest.mark.parametrize("tri", [False, True])
def test_vectorised_shell_energy_matches_loop(tri):
    X = np.array([[0, 0, 0], [10, 0, 0.5], [10, 8, 1.0], [0, 9, 0.2]], float)
    Xall = np.vstack([X, X])
    c, r = np.array([[0, 1, 2, 3]]), np.array([[4, 5, 6, 7]])
    if tri:
        c, r = c[:, :3], r[:, :3]
    b = S.ShellBlock(c, r, Xall, S.S3 if tri else S.S4, M.LinearElastic(70e3, 0.3, alpha=1e-5), 1.2)
    Xe = jnp.asarray(Xall[np.asarray(b.conn[0])])
    D = b.directors[0]
    Te = jnp.ones((8, 2)) * jnp.array([20.0, 0.0])
    ue = jnp.asarray(np.random.default_rng(0).normal(size=(8, 3)) * 0.1)
    assert np.isclose(b._energy(Xe, ue, D, Te), b._energy_loop(Xe, ue, D, Te), rtol=1e-12)
    assert np.allclose(jax.grad(b._energy, 1)(Xe, ue, D, Te), jax.grad(b._energy_loop, 1)(Xe, ue, D, Te),
                       rtol=1e-10, atol=1e-10)


def _coo_reference(ops, ndof):
    rows, cols, vals = [], [], []
    for d, K in ops:
        d, K = np.asarray(d), np.asarray(K)
        nd = d.shape[1]
        rows.append(np.repeat(d, nd, axis=1).ravel())
        cols.append(np.tile(d, (1, nd)).ravel())
        vals.append(K.reshape(-1))
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(ndof, ndof)).tocsr()


def test_cached_assembly_and_bc_matrix():
    X, c = mesh.box_hex(3, 2, 2, 3, 2, 2)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8_PLAIN, gfem.LinearElastic(210e3, 0.3))
    ops = m.stiffness_ops(jnp.zeros(m.ndof), m.init_state())
    extra = (jnp.arange(m.ndof)[:, None], jnp.full((m.ndof, 1, 1), 5.0))
    for _ in range(3):                                   # second/third call: cached pattern
        A = ops_assemble(ops + [extra], m.ndof)
        ref = _coo_reference(ops + [extra], m.ndof)
        assert abs(A - ref).max() <= 1e-12 * abs(ref).max()
    A.data[:] = 0.0                                      # callers may modify the result ...
    A2 = ops_assemble(ops + [extra], m.ndof)             # ... without corrupting the cache
    assert abs(A2 - ref).max() <= 1e-12 * abs(ref).max()
    free = np.ones(m.ndof)
    free[:12] = 0
    D = sp.diags(free)
    ref_bc = (D @ ref @ D + sp.diags(1 - free)).tocsr()
    assert abs(linalg.bc_matrix(ref, free) - ref_bc).max() == 0.0


@pytest.mark.parametrize("backend", ["superlu", "pardiso"])
def test_direct_backends(backend):
    if backend == "pardiso" and not linalg.pardiso_available():
        pytest.skip("pypardiso not installed")
    rng = np.random.default_rng(0)
    n = 300
    B = sp.random(n, n, density=0.02, random_state=1)
    Asym = (B @ B.T + sp.eye(n) * 5).tocsr()             # SPD
    Auns = (Asym + 0.3 * sp.random(n, n, density=0.01, random_state=2)).tocsr()
    for A in (Asym, Auns):
        b = rng.normal(size=n)
        d = linalg.Direct(A, backend=backend)
        x = d.solve(b)
        assert np.linalg.norm(A @ x - b) <= 1e-10 * np.linalg.norm(b)
        assert d.symmetric == (A is Asym)


def test_block_products_and_block_pcg():
    X, c = mesh.box_hex(4, 1, 1, 8, 2, 2)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8_PLAIN, gfem.LinearElastic(210e3, 0.3))
    ops = m.stiffness_ops(jnp.zeros(m.ndof), m.init_state())
    V = jax.random.normal(jax.random.PRNGKey(1), (m.ndof, 5))
    ref = jnp.stack([gfem.model.ops_matvec(ops, V[:, k], m.ndof) for k in range(5)], 1)
    assert np.allclose(gather_matmat(m.gather(), ops, V), ref, rtol=1e-12, atol=1e-9)
    assert np.allclose(ops_matmat(ops, V, m.ndof), ref, rtol=1e-12, atol=1e-9)
    free = jnp.asarray((X[:, 0] > 1e-9).repeat(3).astype(float))
    A = lambda W: free[:, None] * gather_matmat(m.gather(), ops, free[:, None] * W) + (1 - free[:, None]) * W
    Bm = free[:, None] * V
    Xs, k, rr = linalg.block_pcg(A, Bm, tol=1e-10, maxiter=5000)
    for j in range(5):
        x1, _, _ = linalg.pcg(lambda w: A(w[:, None])[:, 0], Bm[:, j], tol=1e-10, maxiter=5000)
        assert np.allclose(Xs[:, j], x1, rtol=1e-7, atol=1e-9 * float(jnp.abs(x1).max()))


@pytest.mark.parametrize("precond", ["amg", "jacobi"])
def test_multi_load_cases_match_direct(precond):
    from gfem.optimize import multi_load_cases
    X, c = mesh.hex8_to_hex20(*mesh.box_hex(20, 2, 2, 10, 2, 2))
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX20R, gfem.LinearElastic(210e3, 0.3))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    tip = mesh.nodes_where(X, lambda x, y, z: x > 20 - 1e-9)
    F = np.zeros((3, m.ndof))
    F[0, tip * 3 + 1] = 1.0
    F[1, tip * 3 + 2] = 1.0
    F[2, tip * 3 + 0] = 1.0
    st = gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)])
    U = np.asarray(multi_load_cases(m, st, F, precond=precond, cg_tol=1e-10))
    for k in range(3):
        u = np.asarray(gfem.StaticSolver(m, verbose=False, linear_solver="direct").solve(
            gfem.Step(bcs=st.bcs, dloads=[(F[k],)]))[0])
        assert np.abs(U[k] - u).max() <= 1e-7 * np.abs(u).max()


def test_autojit_matches_inline_and_is_cached():
    X, c = mesh.box_hex(2, 1, 1, 4, 2, 2)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8, gfem.J2Plasticity(210e3, 0.3, [[250, 0], [400, 0.2]]))
    u = jax.random.normal(jax.random.PRNGKey(0), (m.ndof,)) * 1e-3
    s = m.init_state()
    m.no_autojit = True
    ref = m.stresses(u, s)[0]["MISES"]
    m.no_autojit = False
    out = m.stresses(u, s)[0]["MISES"]
    n_cached = len(m._jit_cache)
    m.stresses(u, s)
    assert np.allclose(out, ref, rtol=1e-12) and len(m._jit_cache) == n_cached


def test_repeated_static_solves_reuse_kernels():
    X, c = mesh.box_hex(4, 1, 1, 8, 2, 2)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8, gfem.LinearElastic(210e3, 0.3))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    st = gfem.Step(bcs=[(fix, d, 0.0) for d in range(3)], loads=[(mesh.nodes_where(X, lambda x, y, z: x > 4 - 1e-9), 1, -1.0)])
    u1 = gfem.StaticSolver(m, verbose=False).solve(st)[0]
    n = len(m._jit_cache)
    u2 = gfem.StaticSolver(m, verbose=False).solve(st)[0]
    assert len(m._jit_cache) == n and np.allclose(u1, u2, rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", ["plate_ss_uniform", "plate_clamped_uniform", "euler_column_beam",
                                  "cantilever_frequency_beam"])
def test_literature_benchmarks(case):
    from gfem import validation
    r = getattr(validation, case)()[0]
    assert abs(r["error_pct"]) < 0.5, r


@pytest.mark.parametrize("et", ["HEX8", "HEX8_PLAIN", "TET10"])
@pytest.mark.parametrize("matname", ["linear", "ortho", "j2"])
def test_element_tangent_is_derivative_of_force(et, matname):
    """Closed-form B-bar / constant-tangent paths: K_e == d f_e / d u_e (consistent tangent)."""
    from gfem import elements as EL
    mats = dict(linear=gfem.LinearElastic(210e3, 0.3, alpha=1e-5),
                ortho=gfem.OrthotropicElastic(150e3, 10e3, 12e3, 0.3, 0.25, 0.4, 5e3, 6e3, 3e3),
                j2=gfem.J2Plasticity(210e3, 0.3, [[250, 0], [400, 0.2]]))
    X, c = mesh.box_hex(2, 1, 1, 2, 2, 1)
    X = X + np.random.default_rng(0).normal(size=X.shape) * 0.03
    etype = getattr(EL, et)
    if et == "TET10":
        X, c = mesh.tet4_to_tet10(*mesh.hex_to_tet4(X, c))
    b = gfem.model.Block(c, etype, mats[matname])
    Xe = jnp.asarray(X)[b.conn]
    ue = jnp.asarray(np.random.default_rng(1).normal(size=(b.ne, etype.nnode, 3)) * 3e-3)
    se = b.init_state()
    Te = jnp.zeros((b.ne, etype.nnode, 2)).at[..., 0].set(30.0)
    scv = jnp.zeros((b.ne, 10)).at[:, 0].set(1.0)
    K = b.stiff(Xe, ue, se, Te, scv)
    # derivative of the (vmapped) element force with respect to the element displacements
    J = jax.jacfwd(lambda u: b.force(Xe, u, se, Te, scv)[0])(ue)          # (ne, nn, 3, ne, nn, 3)
    Jd = jnp.stack([J[e, :, :, e].reshape(etype.nnode * 3, -1) for e in range(b.ne)])
    assert np.allclose(K, Jd, rtol=1e-9, atol=1e-9 * float(jnp.abs(Jd).max()))


def test_explicit_linear_ebe_matches_full_update():
    X, c = mesh.box_hex(10.0, 1.0, 1.0, 20, 2, 2)
    m = gfem.Model(X)
    m.add_block(c, gfem.HEX8, gfem.LinearElastic(210e3, 0.3, density=7.85e-9, alpha=1.2e-5))
    fix = mesh.nodes_where(X, lambda x, y, z: x < 1e-9)
    tip = mesh.nodes_where(X, lambda x, y, z: x > 10 - 1e-9)
    st = gfem.Step(kind="explicit", time_period=300 * 0.8 * m.stable_dt(), bcs=[(fix, d, 0.0) for d in range(3)],
                   loads=[(tip, 1, -1.0 / len(tip))], frames=2, temperature=np.full(len(X), 50.0))
    u1, v1, _ = gfem.ExplicitSolver(m, verbose=False, linear_ebe=True).solve(st)
    u0, v0, _ = gfem.ExplicitSolver(m, verbose=False, linear_ebe=False).solve(st)
    assert np.abs(u1 - u0).max() <= 1e-9 * np.abs(u0).max()
