"""Batched tridiagonal line solver in pure PyTorch (no compiled extension).

Solves, independently for every line along `dim`,
    a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i
by parallel cyclic reduction (PCR): log2(n) fully vectorised sweeps, so the GPU sees a handful
of large elementwise kernels instead of n sequential steps.

* periodic=True  : cyclic system (a_0 couples to x_{n-1}, c_{n-1} to x_0).
* periodic=False : a_0 and c_{n-1} are ignored.
Bounded lines may have any length (out-of-range couplings are zero, so the cyclic shifts never mix
across the ends). Periodic lines of non-power-of-two length use a dense fallback.

Gradients use the implicit adjoint (one extra solve with the transposed bands); nothing from
the reduction sweeps is stored, so memory is one output tensor per solve.
The matrices must be strictly diagonally dominant (ALRO's are, by construction).
"""
from __future__ import annotations
import torch


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _pcr_cyclic(a, b, c, d, dim):
    """PCR: periodic systems need a power-of-two length; bounded systems (a_0 = c_{n-1} = 0) any length."""
    n = d.shape[dim]
    a, b, c = torch.broadcast_tensors(a, b, c)
    s = 1
    while s < n:
        abc = torch.stack([a, -b, c], 0)
        m = torch.roll(abc, s, dim + 1)          # rows i-s : (a, -b, c)
        p = torch.roll(abc, -s, dim + 1)         # rows i+s
        alpha = a / m[1]                         # -a_i / b_{i-s}
        gamma = c / p[1]                         # -c_i / b_{i+s}
        d = torch.addcmul(torch.addcmul(d, alpha, torch.roll(d, s, dim)), gamma, torch.roll(d, -s, dim))
        b = torch.addcmul(torch.addcmul(b, alpha, m[2]), gamma, p[0])
        a = alpha * m[0]
        c = gamma * p[2]
        s *= 2
    return d / (a + b + c)


_pcr = _pcr_cyclic
_BACKEND = "pcr"


def set_backend(name: str):
    """'pcr' (default, pure elementwise kernels) or 'dense' (batched LU via torch.linalg.solve)."""
    global _BACKEND
    assert name in ("pcr", "dense"); _BACKEND = name


def compile_solver(**kw):
    """Fuse each PCR sweep into a few kernels with torch.compile (optional; first call takes a while)."""
    global _pcr
    _pcr = torch.compile(_pcr_cyclic, **kw)


def _solve_nograd(a, b, c, d, dim, periodic):
    n = d.shape[dim]
    if periodic and not _is_pow2(n):
        return _dense_solve(a, b, c, d, dim, True)
    if not periodic:
        # zero the out-of-range couplings; PCR then never mixes across the wrap, so any length works
        idx = torch.arange(n, device=d.device)
        shape = [1] * d.dim(); shape[dim] = n
        a = a * (idx > 0).to(a.dtype).view(shape)
        c = c * (idx < n - 1).to(c.dtype).view(shape)
    return _pcr(a, b, c, d, dim)


def _dense_solve(a, b, c, d, dim, periodic, rhs_dim=None):
    """Assemble dense matrices and call torch.linalg.solve (differentiable by autograd).
    If the bands have size 1 along `rhs_dim`, that axis of `d` is treated as multiple right-hand sides."""
    multi = rhs_dim is not None and a.shape[rhs_dim] == 1 and b.shape[rhs_dim] == 1 and c.shape[rhs_dim] == 1
    if multi:
        a, b, c = (t.squeeze(rhs_dim).movedim(dim - 1 if dim > rhs_dim else dim, -1) for t in (a, b, c))
        d = d.movedim(dim, -1).movedim(rhs_dim, -1)                # [..., n, R]
    else:
        full = torch.broadcast_shapes(a.shape, b.shape, c.shape, d.shape)
        a, b, c, d = (t.expand(full).movedim(dim, -1) for t in (a, b, c, d))
        d = d.unsqueeze(-1)
    n = b.shape[-1]
    A = torch.diag_embed(b)
    if periodic:
        A = A + torch.roll(torch.diag_embed(a), -1, -1) + torch.roll(torch.diag_embed(c), 1, -1)
    else:
        A = A + torch.diag_embed(a[..., 1:], -1) + torch.diag_embed(c[..., :-1], 1)
    x = torch.linalg.solve(A, d)
    return x.movedim(-1, rhs_dim).movedim(-1, dim) if multi else x.squeeze(-1).movedim(-1, dim)


def _unbroadcast(g, shape):
    while g.dim() > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdim=True)
    return g


class _TriSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, c, d, dim, periodic):
        x = _solve_nograd(a, b, c, d, dim, periodic)
        ctx.dim, ctx.periodic = dim, periodic
        ctx.save_for_backward(a, b, c, x)
        return x

    @staticmethod
    def backward(ctx, g):
        a, b, c, x = ctx.saved_tensors
        dim, periodic = ctx.dim, ctx.periodic
        n = x.shape[dim]
        if not periodic:
            idx = torch.arange(n, device=x.device)
            shape = [1] * x.dim(); shape[dim] = n
            lo = (idx > 0).to(x.dtype).view(shape)
            hi = (idx < n - 1).to(x.dtype).view(shape)
            a_e, c_e = a * lo, c * hi
        else:
            lo = hi = None
            a_e, c_e = a, c
        # transposed bands: (A^T)_{i,i-1} = c_{i-1},  (A^T)_{i,i+1} = a_{i+1}
        lam = _solve_nograd(torch.roll(c_e, 1, dim), b, torch.roll(a_e, -1, dim), g, dim, periodic)
        ga = -lam * torch.roll(x, 1, dim)
        gc = -lam * torch.roll(x, -1, dim)
        if not periodic:
            ga, gc = ga * lo, gc * hi
        gb = -lam * x
        return (_unbroadcast(ga, a.shape), _unbroadcast(gb, b.shape), _unbroadcast(gc, c.shape),
                lam, None, None)


def tridiag_solve(a, b, c, d, dim: int = -1, periodic: bool = False, rhs_dim=None):
    """Solve the tridiagonal systems along `dim`. Bands broadcast against `d`. Runs in float32 or wider."""
    dim = dim % d.dim()
    if d.dtype in (torch.float16, torch.bfloat16):
        a, b, c, d = a.float(), b.float(), c.float(), d.float()
    if _BACKEND == "dense":
        return _dense_solve(a, b, c, d, dim, periodic, rhs_dim)
    return _TriSolve.apply(a, b, c, d, dim, periodic)
