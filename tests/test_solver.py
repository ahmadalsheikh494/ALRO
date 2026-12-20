import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from alro.solver import tridiag_solve, _dense_solve
torch.manual_seed(0)


def make(n, periodic, dtype, alpha=10.0, B=2, G=3, R=4, other=5):
    K = alpha * (0.1 + 2.9 * torch.rand(B, G, 1, other, n, dtype=dtype))
    f = 0.9 * (torch.rand(B, G, 1, other, n, dtype=dtype) - 0.5)
    e = 1 + 4 * torch.rand(B, G, 1, other, n, dtype=dtype)
    Kl, fl = torch.roll(K, 1, -1), torch.roll(f, 1, -1)
    a, c, b = -Kl - fl, -K + f, e + K + Kl
    d = torch.randn(B, G, R, other, n, dtype=dtype)
    return a, b, c, d


def rel(x, y): return float((x - y).norm() / y.norm())


def test_forward():
    for n in (8, 32, 64, 43, 85, 128):
        for periodic in (False, True):
            for alpha in (1.0, 100.0, 4096.0):
                a, b, c, d = make(n, periodic, torch.float64, alpha)
                ref = _dense_solve(a, b, c, d, 4, periodic)
                e64 = rel(tridiag_solve(a, b, c, d, 4, periodic), ref)
                e32 = rel(tridiag_solve(a.float(), b.float(), c.float(), d.float(), 4, periodic).double(), ref)
                print(f"n={n:4d} periodic={periodic!s:5} alpha={alpha:7.0f}  fp64 err {e64:.1e}  fp32 err {e32:.1e}")
                assert e64 < 1e-9, e64
                assert e32 < 2e-3, e32


def test_other_dim():
    a, b, c, d = make(32, True, torch.float64)
    x1 = tridiag_solve(a, b, c, d, 4, True)
    t = lambda z: z.transpose(3, 4).contiguous()
    x2 = tridiag_solve(t(a), t(b), t(c), t(d), 3, True)
    assert rel(t(x2), x1) < 1e-12
    print("dim-agnostic ok")


def test_grad():
    for n, periodic in ((8, True), (7, False), (6, True), (16, False)):
        a, b, c, d = make(n, periodic, torch.float64, alpha=3.0, B=1, G=2, R=2, other=2)
        for t in (a, b, c, d): t.requires_grad_(True)
        ok = torch.autograd.gradcheck(lambda a, b, c, d: tridiag_solve(a, b, c, d, 4, periodic), (a, b, c, d), eps=1e-6, atol=1e-6)
        print(f"gradcheck n={n} periodic={periodic}: {ok}")
        assert ok


def test_dense_backend_matches():
    """Full model: PCR backend and dense-LU backend give the same output and gradients."""
    from alro import ALROFast
    from alro.solver import set_backend
    for mode, bc, grid, inch, ri in (("static", "dirichlet", 22, 3, None), ("dynamic", "periodic", 16, 12, 9), ("static", "neumann", 12, 3, None)):
        torch.manual_seed(1)
        m = ALROFast(inch, 1, mode, bc, grid=grid, width=32, groups=4, group_ch=4, blocks=2, residual_index=ri).double()
        for p in m.parameters(): p.data += 0.05 * torch.randn_like(p)          # leave the zero-init point
        x = torch.randn(3, inch, grid, grid, dtype=torch.float64)
        outs = []
        for be in ("pcr", "dense"):
            set_backend(be); m.zero_grad(); y = m(x); (y ** 2).mean().backward()
            outs.append((y.detach(), torch.cat([p.grad.flatten() for p in m.parameters()])))
        set_backend("pcr")
        ey, eg = rel(outs[0][0], outs[1][0]), rel(outs[0][1], outs[1][1])
        print(f"{mode}/{bc}: output diff {ey:.1e}, gradient diff {eg:.1e}, grad norm {float(outs[0][1].norm()):.2e}")
        assert ey < 1e-9 and eg < 1e-7


if __name__ == "__main__":
    test_forward(); test_other_dim(); test_grad(); test_dense_backend_matches(); print("ALL SOLVER TESTS PASSED")
