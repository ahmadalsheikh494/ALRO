"""Benchmark suites beyond FNO's Darcy/Navier-Stokes.

Suite 1 — Geo-FNO / Transolver "standard benchmarks" (structured meshes):
    airfoil      NACA_Cylinder_{X,Y,Q}.npy     mesh coords (221x51) -> Mach number            train 1000 / test 200
    pipe         Pipe_{X,Y,Q}.npy              mesh coords (129x129) -> x-velocity            train 1000 / test 200
    plasticity   plas_N987_T20.mat             die profile (101x31) -> displacement 20 t x 4  train 900  / test 80
  Splits, output channels and file layouts follow thuml/Neural-Solver-Library (the Transolver code).
  (Elasticity is a point cloud and is not supported by grid models.)

Suite 2 — CNO "representative PDE benchmarks" (Raonic et al. 2023), 64x64 or 128x128 Cartesian grids:
    poisson, wave, allen_cahn, transport_smooth, transport_disc, shear_layer (Navier-Stokes),
    cno_darcy, cno_airfoil (compressible Euler)
  Files, h5 keys, splits and min-max normalisation follow camlab-ethz/ConvolutionalNeuralOperator
  (CNO2d_classic/Problems/CNOBenchmarks.py). Errors are computed in that normalised space, so they are
  comparable to the CNO paper's numbers (which report the median relative L1 error in %).
  Each task also has an out-of-distribution test set (the *_OUT.h5 files).

Every loader returns the same task dict as alro.data: x/y tensors [N, C, H, W] (normalised), an optional
validity mask [N, 1, H, W], an output normaliser, grid size, boundary type and default training settings.
"""
from __future__ import annotations
import os
import numpy as np
import torch

from .data import _loadmat


class ChannelNormalizer:
    """Per-channel z-score (statistics from the training set)."""
    def __init__(self, x):
        self.mean = x.mean(dim=(0, 2, 3), keepdim=True)
        self.std = x.std(dim=(0, 2, 3), keepdim=True) + 1e-8

    def enc(self, x): return (x - self.mean.to(x.device)) / self.std.to(x.device)
    def dec(self, x): return x * self.std.to(x.device) + self.mean.to(x.device)


def _grid_coords(H, W, periodic=False):
    gy = torch.arange(H, dtype=torch.float32) / H if periodic else torch.linspace(0, 1, H)
    gx = torch.arange(W, dtype=torch.float32) / W if periodic else torch.linspace(0, 1, W)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack([xx, yy])                                    # [2,H,W]


def _pack(splits, *, name, boundary, add_coords, epochs, batch, mask_fn=None, periodic=False, info=""):
    """splits: dict split -> (x_raw [N,Ci,H,W], y_raw [N,Co,H,W]); 'train' required, 'val' optional."""
    xtr, ytr = splits["train"]
    xn, yn = ChannelNormalizer(xtr), ChannelNormalizer(ytr)
    H, W = xtr.shape[-2:]
    c = _grid_coords(H, W, periodic)
    out = {}
    for k, (x, y) in splits.items():
        m = mask_fn(x) if mask_fn else None
        xe = xn.enc(x)
        if add_coords:
            xe = torch.cat([xe, c[None].expand(len(x), -1, -1, -1)], 1)
        out[k] = (xe.contiguous(), yn.enc(y).contiguous(), m)
    return {"pde": name, "train": out["train"], "val": out.get("val"), "test": out["test"],
            "extra_tests": {k: v for k, v in out.items() if k not in ("train", "val", "test")},
            "ynorm": yn, "grid": (H, W), "in_ch": out["train"][0].shape[1], "out_ch": ytr.shape[1],
            "boundary": boundary, "mode": "static", "residual_index": None, "loss": "rel_l2",
            "epochs": epochs, "batch": batch, "info": info}


# ============================================================================ Geo-FNO / Transolver suite
def load_airfoil(data_dir, ntrain=1000, ntest=200, nval=100):
    d = os.path.join(data_dir, "airfoil")
    X = np.load(os.path.join(d, "NACA_Cylinder_X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(d, "NACA_Cylinder_Y.npy"), mmap_mode="r")
    Q = np.load(os.path.join(d, "NACA_Cylinder_Q.npy"), mmap_mode="r")
    return _geo_pack(X, Y, Q, 4, ntrain, ntest, nval, "airfoil", info="mesh (x,y) -> Mach number, 221x51 C-mesh")


def load_pipe(data_dir, ntrain=1000, ntest=200, nval=100):
    d = os.path.join(data_dir, "pipe")
    X = np.load(os.path.join(d, "Pipe_X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(d, "Pipe_Y.npy"), mmap_mode="r")
    Q = np.load(os.path.join(d, "Pipe_Q.npy"), mmap_mode="r")
    return _geo_pack(X, Y, Q, 0, ntrain, ntest, nval, "pipe", info="mesh (x,y) -> x-velocity, 129x129")


def _geo_pack(X, Y, Q, qidx, ntrain, ntest, nval, name, info):
    """Train = first ntrain, test = next ntest (Neural-Solver-Library); validation = the nval samples after
    the test block (never used by the reference code, so the training and test sets are unchanged)."""
    def take(a, b):
        x = torch.from_numpy(np.stack([np.asarray(X[a:b]), np.asarray(Y[a:b])], 1).astype(np.float32))
        y = torch.from_numpy(np.asarray(Q[a:b, qidx], dtype=np.float32))[:, None]
        return x, y
    splits = {"train": take(0, ntrain), "test": take(ntrain, ntrain + ntest)}
    if nval and len(X) >= ntrain + ntest + nval:
        splits["val"] = take(ntrain + ntest, ntrain + ntest + nval)
    return _pack(splits, name=name, boundary="neumann", add_coords=True, epochs=500, batch=8, info=info)


def load_plasticity(data_dir, ntrain=900, ntest=80):
    """Die profile (101,) repeated over the 31-cell second axis -> displacement field, 20 times x 4 channels
    (output channel = 4*t + c). No validation set (as in the reference): the final epoch is used."""
    m = _loadmat(os.path.join(data_dir, "plas", "plas_N987_T20.mat"), ("input", "output"))
    inp, outp = torch.from_numpy(m["input"]), torch.from_numpy(m["output"])         # [987,101], [987,101,31,20,4]
    N, H, W, T, C = outp.shape
    x = inp[:, :, None].expand(N, H, W)[:, None].contiguous()
    y = outp.permute(0, 3, 4, 1, 2).reshape(N, T * C, H, W).contiguous()
    splits = {"train": (x[:ntrain], y[:ntrain]), "test": (x[-ntest:], y[-ntest:])}
    return _pack(splits, name="plasticity", boundary="neumann", add_coords=True, epochs=500, batch=8,
                 info="die profile -> 20 x 4 displacement fields, 101x31")


# ============================================================================ CNO representative benchmarks
# name: (in-dist file, ood file, key format, n_train, (val_start, n_val), (test_start, n_test), norm, size, boundary)
# Boundaries were checked on the released data with diagnose_bc.py: constant boundary values -> dirichlet,
# Allen-Cahn and the shear layer are periodic, the CNO airfoil is neither (neumann).
CNO_TASKS = {
    "poisson":          ("PoissonData_64x64_IN.h5", "PoissonData_64x64_OUT.h5", "Sample_{i}", 1024, (1024, 128), (1152, 256), ("min_inp", "max_inp", "min_out", "max_out"), 64, "dirichlet"),
    "wave":             ("WaveData_64x64_IN.h5", "WaveData_64x64_OUT.h5", "Sample_{i}_t_5", 512, (1024, 128), (1152, 256), ("min_u0", "max_u0", "min_u", "max_u"), 64, "dirichlet"),
    "allen_cahn":       ("AllenCahn_64x64_IN.h5", "AllenCahn_64x64_OUT.h5", "Sample_{i}", 256, (256, 128), (384, 128), ("min_u0", "max_u0", "min_u", "max_u"), 64, "periodic"),
    "transport_smooth": ("ContTranslation_64x64_IN.h5", "ContTranslation_64x64_OUT.h5", "Sample_{i}", 512, (512, 256), (768, 256), None, 64, "dirichlet"),
    "transport_disc":   ("DiscTranslation_64x64_IN.h5", "DiscTranslation_64x64_OUT.h5", "Sample_{i}", 512, (512, 256), (768, 256), None, 64, "dirichlet"),
    "shear_layer":      ("NavierStokes_64x64_IN.h5", "NavierStokes_128x128_OUT.h5", "Sample_{i}", 750, (768, 128), (896, 128), "shear", 64, "periodic"),
    "cno_darcy":        ("Darcy_64x64_IN.h5", "Darcy_64x64_OUT.h5", "sample_{i}", 256, (256, 128), (384, 128), ("min_u0", "max_u0", "min_u", "max_u"), 64, "dirichlet"),
    "cno_airfoil":      ("Airfoil_128x128_IN.h5", "Airfoil_128x128_OUT.h5", "Sample_{i}", 750, (750, 128), (878, 128), None, 128, "neumann"),
}
_SHEAR = (1.4307903051376343, -1.4307903051376343, 2.0603253841400146, -2.0383243560791016)   # as in CNOBenchmarks.py


def _fourier_downsample(u, N):
    """CNO's spectral downsampling (used for the 128x128 out-of-distribution shear-layer file)."""
    N_old = u.shape[-2]
    f = np.fft.fftfreq(N_old, d=1 / N_old)
    sel = (f >= -N / 2) & (f <= N / 2 - 1)
    uh = np.fft.fft2(u, norm="forward")[..., sel, :][..., :, sel]
    return np.fft.ifft2(uh, norm="forward").real


def load_cno_task(name, data_dir, ntrain=None):
    import h5py
    fin, fout, key, n_train, (v0, nv), (t0, nt), norm, s, bc = CNO_TASKS[name]
    d = os.path.join(data_dir, "cno")
    n_train = ntrain or n_train
    if norm == "shear":
        lo_i, hi_i, lo_o, hi_o = _SHEAR
    elif norm is not None:
        with h5py.File(os.path.join(d, fin), "r") as f:
            names = next((ks for ks in (norm, ("min_u0", "max_u0", "min_u", "max_u"), ("min_inp", "max_inp", "min_out", "max_out"))
                          if all(k in f for k in ks)), None)
            if names is not None:
                lo_i, hi_i, lo_o, hi_o = (float(f[k][()]) for k in names)
            else:
                # some released files lack the constants the CNO code reads: use the training-set min/max instead
                xs = np.stack([np.asarray(f[key.format(i=i)]["input"]) for i in range(n_train)])
                ys = np.stack([np.asarray(f[key.format(i=i)]["output"]) for i in range(n_train)])
                lo_i, hi_i, lo_o, hi_o = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
                print(f"note: {fin} has no stored min/max; using training-set min/max "
                      f"(in [{lo_i:.4g}, {hi_i:.4g}], out [{lo_o:.4g}, {hi_o:.4g}])", flush=True)

    def read(fname, start, n):
        xs, ys = [], []
        with h5py.File(os.path.join(d, fname), "r") as f:
            for i in range(start, start + n):
                g = f[key.format(i=i)]
                xs.append(np.asarray(g["input"], dtype=np.float64)); ys.append(np.asarray(g["output"], dtype=np.float64))
        x, y = np.stack(xs), np.stack(ys)
        x, y = x.reshape(n, *x.shape[-2:]), y.reshape(n, *y.shape[-2:])
        if x.shape[-1] != s:                                         # OOD shear layer is 128x128
            x, y = _fourier_downsample(x, s), _fourier_downsample(y, s)
        if norm is not None:
            x, y = (x - lo_i) / (hi_i - lo_i), (y - lo_o) / (hi_o - lo_o)
        return torch.from_numpy(x.astype(np.float32))[:, None], torch.from_numpy(y.astype(np.float32))[:, None]

    splits = {"train": read(fin, 0, n_train), "val": read(fin, v0, nv), "test": read(fin, t0, nt)}
    if os.path.exists(os.path.join(d, fout)):
        splits["test_ood"] = read(fout, 0, nt)
    mask_fn = None
    if name == "cno_airfoil":
        # CNO sets prediction and target to 1 wherever the input equals 1 (inside the airfoil): exclude those cells
        mask_fn = lambda x_raw: (x_raw != 1).to(torch.float32)
    return _pack(splits, name=name, boundary=bc, add_coords=True, epochs=500, batch=16, mask_fn=mask_fn,
                 periodic=bc == "periodic", info=f"CNO benchmark '{name}', {s}x{s}, metric space = CNO's normalisation")


SUITES = {
    "fno": ["darcy", "ns"],
    "transolver": ["airfoil", "pipe", "plasticity", "darcy", "ns"],
    "cno": list(CNO_TASKS),
}


def get_task(name, data_dir, synthetic=False, **kw):
    """Unified entry point: returns the task dict for any supported benchmark."""
    if name in ("darcy", "ns"):
        from .data import get_data
        D = get_data(name, data_dir, synthetic, **kw)
        static = name == "darcy"
        for k in ("train", "val", "test"):
            D[k] = (*D[k], None)
        g = D["grid"]
        D.update(grid=(g, g), out_ch=1, boundary="dirichlet" if static else "periodic",
                 mode="static" if static else "dynamic", loss="rel_l2" if static else "mse",
                 epochs=300 if static else 150, batch=8 if static else 16, extra_tests={},
                 info="FNO Darcy piececonst 85x85" if static else "FNO Navier-Stokes nu=1e-5, 10 frames -> next")
        if synthetic: D["info"] = "synthetic " + name
        return D
    return load_task(name, data_dir, **kw)


ALL_TASKS = ["darcy", "ns", "airfoil", "pipe", "plasticity"] + list(CNO_TASKS)


def load_task(name, data_dir, **kw):
    if name == "airfoil": return load_airfoil(data_dir, **kw)
    if name == "pipe": return load_pipe(data_dir, **kw)
    if name == "plasticity": return load_plasticity(data_dir, **kw)
    if name in CNO_TASKS: return load_cno_task(name, data_dir, **kw)
    raise ValueError(f"unknown task {name}")
