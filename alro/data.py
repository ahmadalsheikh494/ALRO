"""Datasets: canonical FNO benchmark files (Darcy piececonst r421, Navier-Stokes V1e-5 N1200 T20)
plus built-in generators that need no download (used for smoke tests and small experiments)."""
from __future__ import annotations
import os
import numpy as np
import torch

DARCY_TRAIN = "piececonst_r421_N1024_smooth1.mat"
DARCY_TEST = "piececonst_r421_N1024_smooth2.mat"
NS_FILE = "NavierStokes_V1e-5_N1200_T20.mat"


def _loadmat(path, keys):
    """Read MATLAB v5 (scipy) or v7.3 (HDF5) files; returns float32 arrays in MATLAB axis order."""
    try:
        import scipy.io
        m = scipy.io.loadmat(path, variable_names=list(keys))
        return {k: np.asarray(m[k], dtype=np.float32) for k in keys}
    except (NotImplementedError, ValueError):
        import h5py
        with h5py.File(path, "r") as f:
            return {k: np.asarray(f[k], dtype=np.float32).transpose(*reversed(range(f[k].ndim))) for k in keys}


def _coords(n, periodic):
    g = torch.arange(n, dtype=torch.float32) / n if periodic else torch.linspace(0, 1, n)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([xx, yy])                                   # [2,n,n]


class Normalizer:
    def __init__(self, x): self.mean, self.std = float(x.mean()), float(x.std()) + 1e-8
    def enc(self, x): return (x - self.mean) / self.std
    def dec(self, x): return x * self.std + self.mean
    def state(self): return {"mean": self.mean, "std": self.std}


# ----------------------------------------------------------------------------- Darcy
def load_darcy(data_dir, stride=5, ntrain=1000, nval=24, ntest=100, test_stride=None):
    """FNO protocol: 421x421 -> stride 5 -> 85x85; train/val from smooth1, test from smooth2.
    test_stride: evaluate at another resolution (3 -> 141x141, 2 -> 211x211, 1 -> 421x421) with the same normalisers."""
    tr = _loadmat(os.path.join(data_dir, DARCY_TRAIN), ("coeff", "sol"))
    te = _loadmat(os.path.join(data_dir, DARCY_TEST), ("coeff", "sol"))
    sub = lambda z, s: torch.from_numpy(np.ascontiguousarray(z[:, ::s, ::s]))
    ts = test_stride or stride
    a, u = sub(tr["coeff"][:ntrain + nval], stride), sub(tr["sol"][:ntrain + nval], stride)
    at, ut = sub(te["coeff"][:ntest], ts), sub(te["sol"][:ntest], ts)
    return _pack_darcy(a[:ntrain], u[:ntrain], a[ntrain:ntrain + nval], u[ntrain:ntrain + nval], at, ut)


def _pack_darcy(a, u, av, uv, at, ut):
    na, nu = Normalizer(a), Normalizer(u)
    mk = lambda a_, u_: (torch.cat([na.enc(a_)[:, None], _coords(a_.shape[-1], periodic=False)[None].expand(len(a_), -1, -1, -1)], 1),
                         nu.enc(u_)[:, None])
    return {"pde": "darcy", "train": mk(a, u), "val": mk(av, uv), "test": mk(at, ut), "ynorm": nu,
            "grid": a.shape[-1], "in_ch": 3, "residual_index": None}


def generate_darcy(n_samples, grid=64, seed=0):
    """Piecewise-constant Darcy (a in {12, 3} from a thresholded Gaussian field), f = 1, u = 0 on the boundary.
    Same problem family as the FNO benchmark, solved here with a 5-point scheme on a uniform grid."""
    import scipy.fft, scipy.sparse as sp, scipy.sparse.linalg as spl
    rng = np.random.default_rng(seed)
    n = grid; h = 1.0 / (n + 1)
    k = np.arange(n)
    kk = np.pi ** 2 * (k[:, None] ** 2 + k[None, :] ** 2)
    sq = n * (kk + 9.0) ** -1.0                                     # N(0, (-Lap + 9 I)^-2), Neumann
    sq[0, 0] = 0.0
    A_out, U_out = np.empty((n_samples, n, n), np.float32), np.empty((n_samples, n, n), np.float32)
    idx = np.arange(n * n).reshape(n, n)
    for s in range(n_samples):
        g = scipy.fft.idctn(sq * rng.standard_normal((n, n)), norm="ortho")
        a = np.where(g >= 0, 12.0, 3.0)
        hx = 2 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])     # faces between columns
        hy = 2 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :])
        diag = np.zeros((n, n))
        diag[:, :-1] += hx; diag[:, 1:] += hx; diag[:-1, :] += hy; diag[1:, :] += hy
        diag[:, 0] += a[:, 0]; diag[:, -1] += a[:, -1]; diag[0, :] += a[0, :]; diag[-1, :] += a[-1, :]
        rows = np.concatenate([idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel(), idx.ravel()])
        cols = np.concatenate([idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel(), idx.ravel()])
        vals = np.concatenate([-hx.ravel(), -hx.ravel(), -hy.ravel(), -hy.ravel(), diag.ravel()])
        M = sp.csc_matrix((vals, (rows, cols)), shape=(n * n, n * n))
        A_out[s] = a
        U_out[s] = spl.spsolve(M, np.full(n * n, h * h)).reshape(n, n)
    return torch.from_numpy(A_out), torch.from_numpy(U_out)


def synthetic_darcy(grid=64, ntrain=1000, nval=50, ntest=100, seed=0, cache=None):
    need = ntrain + nval + ntest
    if cache and os.path.exists(cache) and len(torch.load(cache, weights_only=True)[0]) >= need:
        a, u = torch.load(cache, weights_only=True); a, u = a[:need], u[:need]
    else:
        a, u = generate_darcy(ntrain + nval + ntest, grid, seed)
        if cache: torch.save((a, u), cache)
    i, j = ntrain, ntrain + nval
    return _pack_darcy(a[:i], u[:i], a[i:j], u[i:j], a[j:], u[j:])


# ----------------------------------------------------------------------------- Navier-Stokes
def load_ns(data_dir, ntrain=900, nval=100, ntest=200, t_in=10):
    u = torch.from_numpy(_loadmat(os.path.join(data_dir, NS_FILE), ("u",))["u"])      # [N,64,64,T]
    return _pack_ns(u.permute(0, 3, 1, 2).contiguous(), ntrain, nval, ntest, t_in)


def _pack_ns(u, ntrain, nval, ntest, t_in):
    """u: [N,T,H,W]. One-step samples: frames t-t_in..t-1 (+x,y) -> frame t, for t = t_in..T-1."""
    N, T, H, W = u.shape
    norm = Normalizer(u[:ntrain])
    un = norm.enc(u)
    c = _coords(H, periodic=True)

    def transitions(tr):
        xs = torch.stack([tr[:, t - t_in:t] for t in range(t_in, T)], 1).flatten(0, 1)   # [n*(T-t_in), t_in, H, W]
        ys = torch.stack([tr[:, t:t + 1] for t in range(t_in, T)], 1).flatten(0, 1)
        return torch.cat([xs, c[None].expand(len(xs), -1, -1, -1)], 1), ys

    i, j = ntrain, ntrain + nval
    return {"pde": "ns", "train": transitions(un[:i]), "val": transitions(un[i:j]), "test": transitions(un[j:j + ntest]),
            "val_traj": un[i:j], "test_traj": un[j:j + ntest], "coords": c, "ynorm": norm, "grid": H,
            "in_ch": t_in + 2, "residual_index": t_in - 1, "t_in": t_in}


def generate_ns(n_traj, grid=64, T=20, visc=1e-4, dt=1e-2, record_dt=1.0, seed=0, device="cpu", batch=100):
    """2-D vorticity Navier-Stokes on the periodic unit square, pseudo-spectral, 2/3 dealiasing, SSP-RK3 time stepping
    (FNO uses the same equation/forcing/initial-field law). Forcing 0.1*(sin(2pi(x+y)) + cos(2pi(x+y))). Returns [n_traj, T, grid, grid]."""
    g = torch.Generator().manual_seed(seed)
    s = grid
    kmax = s // 2
    k1 = torch.cat([torch.arange(0, kmax), torch.arange(-kmax, 0)]).to(torch.float64)
    ky, kx = torch.meshgrid(k1, k1, indexing="ij")
    kx, ky = kx[:, :kmax + 1].to(device), ky[:, :kmax + 1].to(device)
    lap = 4 * np.pi ** 2 * (kx ** 2 + ky ** 2); lap0 = lap.clone(); lap0[0, 0] = 1.0
    dealias = ((kx.abs() <= 2 / 3 * kmax) & (ky.abs() <= 2 / 3 * kmax)).to(torch.float64)
    t = torch.arange(s, dtype=torch.float64, device=device) / s
    Y, X = torch.meshgrid(t, t, indexing="ij")
    f_h = torch.fft.rfft2(0.1 * (torch.sin(2 * np.pi * (X + Y)) + torch.cos(2 * np.pi * (X + Y))))
    kfull_y, kfull_x = torch.meshgrid(k1, k1, indexing="ij")
    sq = (s ** 2) * 7 ** 1.5 * (4 * np.pi ** 2 * (kfull_x ** 2 + kfull_y ** 2) + 49.0) ** -1.25     # GRF N(0, 7^1.5 (-Lap+49)^-2.5)
    sq[0, 0] = 0.0
    def rhs(w_h):
        psi_h = w_h / lap0
        u = torch.fft.irfft2(2j * np.pi * ky * psi_h, s=(s, s)); v = torch.fft.irfft2(-2j * np.pi * kx * psi_h, s=(s, s))
        wx = torch.fft.irfft2(2j * np.pi * kx * w_h, s=(s, s)); wy = torch.fft.irfft2(2j * np.pi * ky * w_h, s=(s, s))
        return dealias * (f_h - torch.fft.rfft2(u * wx + v * wy)) - visc * lap * w_h

    out, steps = [], int(round(record_dt / dt))
    for b0 in range(0, n_traj, batch):
        nb = min(batch, n_traj - b0)
        xi = torch.complex(torch.randn(nb, s, s, generator=g, dtype=torch.float64), torch.randn(nb, s, s, generator=g, dtype=torch.float64))
        w_h = torch.fft.rfft2(torch.fft.ifft2(sq * xi).real.to(device))
        frames = []
        for _ in range(T):
            for _ in range(steps):                                  # SSP-RK3 (stable for advection, unlike forward Euler)
                w1 = w_h + dt * rhs(w_h)
                w2 = 0.75 * w_h + 0.25 * (w1 + dt * rhs(w1))
                w_h = w_h / 3 + 2 / 3 * (w2 + dt * rhs(w2))
            frames.append(torch.fft.irfft2(w_h, s=(s, s)).float().cpu())
        out.append(torch.stack(frames, 1))
    return torch.cat(out)


def synthetic_ns(grid=64, ntrain=200, nval=30, ntest=50, T=20, t_in=10, visc=1e-4, seed=0, cache=None, sim_grid=None):
    need = ntrain + nval + ntest
    if cache and os.path.exists(cache) and len(torch.load(cache, weights_only=True)) >= need:
        u = torch.load(cache, weights_only=True)[:need]
    else:
        sg = sim_grid or max(grid, 64)
        u = generate_ns(need, sg, T, visc, dt=min(1e-2, 0.64 / sg), seed=seed)
        if sg != grid: u = u[:, :, ::sg // grid, ::sg // grid].contiguous()
        if cache: torch.save(u, cache)
    return _pack_ns(u, ntrain, nval, ntest, t_in)


def get_data(pde, data_dir, synthetic=False, **kw):
    if pde == "darcy":
        return synthetic_darcy(cache=os.path.join(data_dir, f"synthetic_darcy_{kw.get('grid', 64)}.pt"), **kw) if synthetic else load_darcy(data_dir, **kw)
    if pde == "ns":
        return synthetic_ns(cache=os.path.join(data_dir, f"synthetic_ns_{kw.get('grid', 64)}.pt"), **kw) if synthetic else load_ns(data_dir, **kw)
    raise ValueError(pde)
