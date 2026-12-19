"""Closed-form kernels for the tiny matrices of element and material routines.

`jnp.linalg.det` / `jnp.linalg.inv` on (..., 3, 3) arrays lower to batched LAPACK/cuSOLVER LU
calls: a custom call per batch that XLA cannot fuse with the surrounding element arithmetic and
that is expensive to differentiate. For 3x3 matrices the cofactor formulas are exact to rounding,
purely element-wise, fuse into the element kernel and differentiate cheaply - about 10x faster
inside `vmap(jacfwd(...))` element tangents on CPU, and they avoid solver launches on GPUs.
Use only for well-conditioned matrices (element Jacobians, deformation gradients).
"""
import jax.numpy as jnp


def det3(A):
    """Determinant of (..., 3, 3)."""
    return (A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
            - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
            + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0]))


def adj3(A):
    """Adjugate (transposed cofactor matrix) of (..., 3, 3): inv(A) = adj3(A) / det3(A)."""
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    return jnp.stack([jnp.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
                      jnp.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
                      jnp.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1)], -2)


def inv3(A):
    """Inverse of (..., 3, 3)."""
    return adj3(A) / det3(A)[..., None, None]


def inv_det3(A):
    """(inverse, determinant) sharing the cofactors."""
    adj = adj3(A)
    det = A[..., 0, 0] * adj[..., 0, 0] + A[..., 0, 1] * adj[..., 1, 0] + A[..., 0, 2] * adj[..., 2, 0]
    return adj / det[..., None, None], det
