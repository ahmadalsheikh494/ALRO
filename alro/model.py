"""ALRO-Fast: alternating line-resolvent neural operator, built for speed.

Global coupling comes from exact solves of learned, input-dependent tridiagonal line systems
(x-lines then y-lines) on a patch-embedded latent grid. Compared with ALRO V1:
  * one fused solve per direction per block (diffusion + screening + skew transport in one
    system) -> 2 solves/block instead of 3 (static) or 7 (dynamic);
  * the solves act on a narrow slice of S = groups*group_ch channels inside a residual branch;
  * patch embedding (default 2x2) cuts the number of latent pixels by patch**2;
  * pure PyTorch (PCR solver with implicit adjoint) -> no CUDA extension to build.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .solver import tridiag_solve


def _f32(t):
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


class RMSNorm2d(nn.Module):
    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, ch, 1, 1)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(_f32(x).pow(2).mean(1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class LineResolvent(nn.Module):
    """w = (I + alpha*L_kappa + rho + F)^-1 (I - F) u along one axis, for every line and group.

    L_kappa: conductance Laplacian with harmonic-mean face conductances (symmetric, >= 0).
    rho >= 0: screening.  F: skew transport with |f| <= fmax < 0.5, so the system is strictly
    diagonally dominant for any coefficients. With f = 0 this is ALRO's dissipative factor D.
    """
    def __init__(self, boundary: str, fmax: float = 0.45):
        super().__init__()
        assert boundary in ("periodic", "dirichlet", "neumann")
        self.boundary, self.fmax = boundary, fmax

    def forward(self, u, kappa, rho, alpha, f_raw, dim):
        # u: [B,G,R,H,W]; kappa, rho, f_raw: [B,G,1,H,W]; alpha: [1,G,1,1,1]
        periodic = self.boundary == "periodic"
        n = u.shape[dim]
        kn = torch.roll(kappa, -1, dim)
        K = alpha * (2.0 * kappa * kn / (kappa + kn))             # face i+1/2
        if not periodic:
            idx = torch.arange(n, device=u.device)
            shape = [1] * u.dim(); shape[dim] = n
            hi = (idx < n - 1).to(u.dtype).view(shape)
            K = K * hi
        Kl = torch.roll(K, 1, dim)                                # face i-1/2
        b = 1.0 + rho + K + Kl
        if self.boundary == "dirichlet":                          # ghost-zero cells beyond both ends
            ends = ((idx == 0) | (idx == n - 1)).to(u.dtype).view(shape)
            b = b + alpha * kappa * ends
        if f_raw is None:
            return tridiag_solve(-Kl, b, -K, u, dim, periodic, rhs_dim=2)
        f = self.fmax * torch.tanh(0.5 * (f_raw + torch.roll(f_raw, -1, dim)))
        if not periodic:
            f = f * hi
        fl = torch.roll(f, 1, dim)
        rhs = u - f * torch.roll(u, -1, dim) + fl * torch.roll(u, 1, dim)
        return tridiag_solve(-Kl - fl, b, -K + f, rhs, dim, periodic, rhs_dim=2)


class ALROBlock(nn.Module):
    def __init__(self, width, groups, group_ch, boundary, dynamic, lengths, expansion=2,
                 head_hidden=64, dropout=0.0, stream=True):
        super().__init__()
        self.G, self.R, self.S, self.dynamic, self.stream = groups, group_ch, groups * group_ch, dynamic, stream
        pm = "circular" if boundary == "periodic" else "zeros"
        self.norm = RMSNorm2d(width)
        self.nc = 5 if dynamic else 3                              # kx, ky, rho (+ fx, fy)
        self.head = nn.Sequential(
            nn.Conv2d(width, head_hidden, 1), nn.GELU(),
            nn.Conv2d(head_hidden, head_hidden, 3, padding=1, padding_mode=pm, groups=head_hidden),
            nn.GELU(), nn.Conv2d(head_hidden, groups * self.nc, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.proj = nn.Conv2d(width, self.S, 1)
        if stream:                                                # source term starts at zero: pure resolvent at init
            nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
            self.norm2 = RMSNorm2d(width)
        self.dw = nn.Conv2d(width, width, 3, padding=1, padding_mode=pm, groups=width)
        mlp_in = width if stream else self.S + width
        self.mlp = nn.Sequential(nn.Conv2d(mlp_in, expansion * width, 1), nn.GELU(),
                                 nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                 nn.Conv2d(expansion * width, width, 1))
        self.gate = nn.Parameter(torch.full((1, width, 1, 1), 1.0 if stream else 1e-2))
        if stream:
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.res = LineResolvent(boundary)
        # resolvent shifts: alpha = L^2 (L = decay length in units of the line length), x2 / x0.5 learnable
        self.register_buffer("len_frac", torch.tensor(lengths, dtype=torch.float32).view(1, groups, 1, 1, 1))
        self.theta = nn.Parameter(torch.zeros(2, 1, groups, 1, 1, 1))

    def forward(self, z):
        B, C, H, W = z.shape
        h = self.norm(z)
        co = _f32(self.head(h)).view(B, self.G, self.nc, H, W)
        kx = torch.exp(2.3 * torch.tanh(co[:, :, 0:1]))           # in [0.1, 10], 1 at init
        ky = torch.exp(2.3 * torch.tanh(co[:, :, 1:2]))
        rho = 4.0 * torch.sigmoid(co[:, :, 2:3] - 4.0)
        fx = co[:, :, 3:4] if self.dynamic else None
        fy = co[:, :, 4:5] if self.dynamic else None
        mult = torch.exp(math.log(2.0) * torch.tanh(self.theta))
        ax = (self.len_frac * W) ** 2 * mult[0]
        ay = (self.len_frac * H) ** 2 * mult[1]
        u = _f32(self.proj(h))
        if self.stream:                                           # V1-style: the resolvent acts on the stream itself
            u = u + _f32(z[:, :self.S])
        u = u.view(B, self.G, self.R, H, W)
        u = self.res(u, kx, rho, ax, fx, dim=4)                   # x-lines
        u = self.res(u, ky, rho, ay, fy, dim=3)                   # y-lines
        u = u.reshape(B, self.S, H, W).to(z.dtype)
        if self.stream:
            z = torch.cat([u, z[:, self.S:]], 1)
            return z + self.gate * self.mlp(self.dw(self.norm2(z)))
        return z + self.gate * self.mlp(torch.cat([u, self.dw(h)], 1))


class ALROFast(nn.Module):
    def __init__(self, in_ch, out_ch=1, mode="static", boundary="dirichlet", grid=64, width=128,
                 groups=8, group_ch=8, blocks=8, patch=2, expansion=2, dec_ch=32, residual_index=None,
                 max_len_frac=0.5, dropout=0.0, stream=True, transport=True):
        super().__init__()
        assert mode in ("static", "dynamic")
        self.mode, self.boundary, self.patch, self.residual_index = mode, boundary, patch, residual_index
        self.pm = "circular" if boundary == "periodic" else "reflect"
        n_lat = math.ceil(grid / patch)
        lo, hi = 1.0 / n_lat, max_len_frac                         # 1 latent pixel ... max_len_frac of the domain
        lengths = [lo * (hi / lo) ** (g / max(groups - 1, 1)) for g in range(groups)]
        self.lift = nn.Sequential(nn.Conv2d(in_ch, width, patch, stride=patch), nn.GELU(), nn.Conv2d(width, width, 1))
        self.blocks = nn.ModuleList([ALROBlock(width, groups, group_ch, boundary, mode == "dynamic" and transport, lengths,
                                               expansion, dropout=dropout, stream=stream) for _ in range(blocks)])
        self.norm = RMSNorm2d(width)
        self.unpatch = nn.Sequential(nn.Conv2d(width, dec_ch * patch * patch, 1), nn.PixelShuffle(patch))
        self.refine = nn.Sequential(
            nn.Conv2d(dec_ch + in_ch, dec_ch, 3, padding=1, padding_mode=self.pm), nn.GELU(),
            nn.Conv2d(dec_ch, dec_ch, 3, padding=1, padding_mode=self.pm), nn.GELU(),
            nn.Conv2d(dec_ch, out_ch, 1))
        if mode == "dynamic":                                      # start exactly at persistence
            nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x):
        B, _, H, W = x.shape
        p = self.patch
        ph, pw = (-H) % p, (-W) % p
        xin = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        z = self.lift(xin)
        for blk in self.blocks:
            z = blk(z)
        y = self.unpatch(self.norm(z))
        y = self.refine(torch.cat([y, xin], 1))[:, :, :H, :W]
        if self.mode == "dynamic":
            y = y + x[:, self.residual_index:self.residual_index + 1]
        return y


def build_for_task(name, D, **kw):
    """Build the ALRO network for a task specification."""
    if name != "alro":
        raise ValueError("This release supports only ALRO")
    return ALROFast(D["in_ch"], D["out_ch"], D["mode"], D["boundary"],
                    grid=max(D["grid"]), residual_index=D["residual_index"], **kw)


def build_model(name, in_ch, pde, grid, **kw):
    """Shortcut for the FNO benchmarks: pde 'darcy' (static, Dirichlet) or 'ns' (dynamic, periodic)."""
    static = pde == "darcy"
    D = {"in_ch": in_ch, "out_ch": 1, "grid": (grid, grid), "boundary": "dirichlet" if static else "periodic",
         "mode": "static" if static else "dynamic", "residual_index": kw.pop("residual_index", None)}
    return build_for_task(name, D, **kw)


