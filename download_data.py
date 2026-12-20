#!/usr/bin/env python3
"""Get benchmark data into ./data.

  python download_data.py --fno      # Darcy piececonst r421 + Navier-Stokes V1e-5 (Hugging Face mirror)
  python download_data.py --geo      # Airfoil, Pipe, Plasticity from the Hugging Face mirror
  python download_data.py --cno      # CNO representative benchmarks (Zenodo record 10406879, 2.4 GB zip)
  python download_data.py --all

Resulting layout (what train.py expects):
  data/piececonst_r421_N1024_smooth{1,2}.mat, data/NavierStokes_V1e-5_N1200_T20.mat
  data/airfoil/NACA_Cylinder_{X,Y,Q}.npy, data/pipe/Pipe_{X,Y,Q}.npy, data/plas/plas_N987_T20.mat
  data/cno/*.h5

Sources
  FNO:      https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-
  Geo-FNO:  mirror https://huggingface.co/datasets/OneScience-Group/cfd_benchmark (original: Geo-FNO, Li et al. 2022;
            the mirror asks users to check the upstream licence before redistributing)
  CNO:      https://zenodo.org/records/10406879  (Raonic et al. 2023)
If a download is blocked, fetch the files in a browser and place them as above.

No download at all: generate Darcy / Navier-Stokes locally and train with --synthetic
  python download_data.py --generate darcy --grid 85 --n 1124
  python download_data.py --generate ns --grid 64 --sim-grid 256 --n 1200 --visc 1e-5
"""
import argparse, os, shutil, sys, time, zipfile
import torch
from pathlib import Path
from alro.tasks import ALL_TASKS, CNO_TASKS

FNO_FILES = ["piececonst_r421_N1024_smooth1.mat", "piececonst_r421_N1024_smooth2.mat", "NavierStokes_V1e-5_N1200_T20.mat"]
FNO_FOLDER = "https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-"
HF_REPO = "OneScience-Group/cfd_benchmark"
GEO_FILES = {  # repo path -> local path (relative to the data dir)
    "data/airfoil/NACA_Cylinder_X.npy": "airfoil/NACA_Cylinder_X.npy",
    "data/airfoil/NACA_Cylinder_Y.npy": "airfoil/NACA_Cylinder_Y.npy",
    "data/airfoil/NACA_Cylinder_Q.npy": "airfoil/NACA_Cylinder_Q.npy",
    "data/pipe/Pipe_X.npy": "pipe/Pipe_X.npy",
    "data/pipe/Pipe_Y.npy": "pipe/Pipe_Y.npy",
    "data/pipe/Pipe_Q.npy": "pipe/Pipe_Q.npy",
    "data/plas/plas_N987_T20.mat": "plas/plas_N987_T20.mat",
    "data/darcy/piececonst_r421_N1024_smooth1.mat": "piececonst_r421_N1024_smooth1.mat",
    "data/darcy/piececonst_r421_N1024_smooth2.mat": "piececonst_r421_N1024_smooth2.mat",
    "data/ns/NavierStokes_V1e-5_N1200_T20.mat": "NavierStokes_V1e-5_N1200_T20.mat",
}
CNO_URL = "https://zenodo.org/records/10406879/files/data.zip?download=1"



def expected(task):
    if task in CNO_TASKS:
        return ['cno/' + name for name in CNO_TASKS[task][:2]]
    if task == 'darcy':
        return FNO_FILES[:2]
    if task == 'ns':
        return FNO_FILES[2:]
    folder = 'plas' if task == 'plasticity' else task
    return [name for name in GEO_FILES.values() if name.startswith(folder + '/')]


def valid(path):
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with path.open("rb") as f:
        head = f.read(128)
    if path.suffix == '.npy':
        import numpy as np
        try:
            return np.load(path, mmap_mode='r', allow_pickle=False).size > 0
        except (ValueError, OSError, EOFError):
            return False
    if path.suffix == '.mat':
        return head.startswith((b'MATLAB', b'\x89HDF'))
    return head.startswith(b'\x89HDF\r\n\x1a\n')


def fetch(out, tasks, check=False):
    import tempfile
    import urllib.request
    out = Path(out)
    if not check: out.mkdir(parents=True, exist_ok=True)
    files = sorted({f for task in tasks for f in expected(task)})
    missing = [f for f in files if not valid(out/f)]
    if missing and check:
        raise SystemExit('Missing or invalid files:\n' + '\n'.join(missing))
    def install(name, stream):
        dest = out/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name('.partial-' + dest.name)
        with part.open('wb') as f:
            shutil.copyfileobj(stream, f)
        if not valid(part):
            part.unlink()
            raise ValueError('Unexpected file format for ' + name)
        part.replace(dest)
        print('Ready:', name)
    for remote, name in GEO_FILES.items():
        if name in missing:
            from huggingface_hub import hf_hub_download
            print('Downloading', remote, flush=True)
            with tempfile.TemporaryDirectory(dir=out) as staging:
                src = hf_hub_download(HF_REPO, remote, repo_type='dataset', local_dir=staging)
                with open(src, 'rb') as f:
                    install(name, f)
    needed = [name for name in missing if name.startswith('cno/')]
    if needed:
        archive = out/'cno_data.zip'
        if not archive.exists():
            print('Downloading CNO archive (about 2.4 GB)', flush=True)
            part = archive.with_suffix('.part')
            urllib.request.urlretrieve(CNO_URL, part)
            if not zipfile.is_zipfile(part):
                raise ValueError('Invalid archive. Check the Zenodo record or network access.')
            part.replace(archive)
        with zipfile.ZipFile(archive) as z:
            for name in needed:
                items = [i for i in z.infolist() if Path(i.filename).name == Path(name).name and '__MACOSX' not in i.filename]
                if len(items) != 1:
                    raise ValueError('Expected one archive entry for ' + name)
                with z.open(items[0]) as src:
                    install(name, src)
    print('File checks passed for', len(files), 'files across', len(tasks), 'tasks.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--fno", action="store_true")
    ap.add_argument("--geo", action="store_true")
    ap.add_argument("--cno", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--generate", choices=["darcy", "ns"])
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--sim-grid", type=int, default=None, help="NS: simulation resolution (subsampled to --grid)")
    ap.add_argument("--n", type=int, default=None, help="number of samples / trajectories")
    ap.add_argument("--visc", type=float, default=1e-5)
    ap.add_argument("--dt", type=float, default=None, help="NS time step (default: stable choice for sim-grid)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument('--task', choices=ALL_TASKS, action='append', help='repeat for multiple tasks')
    ap.add_argument('--check', action='store_true', help='offline file checks only')
    a = ap.parse_args()
    if a.check and a.generate: ap.error("Cannot combine --check and --generate")
    os.makedirs(a.out, exist_ok=True)
    tasks = set(a.task or [])
    if a.fno: tasks.update(['darcy','ns'])
    if a.geo: tasks.update(['airfoil','pipe','plasticity'])
    if a.cno: tasks.update(CNO_TASKS)
    if a.all or (a.check and not tasks): tasks.update(ALL_TASKS)
    if tasks: fetch(a.out, sorted(tasks), a.check)
    if a.generate == "darcy":
        from alro.data import generate_darcy
        n = a.n or 1124; t = time.time()
        A, U = generate_darcy(n, a.grid, a.seed)
        torch.save((A, U), os.path.join(a.out, f"synthetic_darcy_{a.grid}.pt"))
        print(f"darcy: {n} samples at {a.grid}^2 in {time.time() - t:.0f}s")
    if a.generate == "ns":
        from alro.data import generate_ns
        n = a.n or 1200; sg = a.sim_grid or max(a.grid, 64)
        dt = a.dt or min(1e-2, 1e-2 * 64 / sg)
        dev = "cuda" if torch.cuda.is_available() else "cpu"; t = time.time()
        w = generate_ns(n, sg, T=20, visc=a.visc, dt=dt, seed=a.seed, device=dev)
        if sg != a.grid: w = w[:, :, ::sg // a.grid, ::sg // a.grid].contiguous()
        assert torch.isfinite(w).all(), "simulation went unstable: lower --dt"
        torch.save(w, os.path.join(a.out, f"synthetic_ns_{a.grid}.pt"))
        print(f"ns: {n} trajectories, sim {sg}^2 -> {a.grid}^2, nu={a.visc}, dt={dt}, {time.time() - t:.0f}s")
    if not (tasks or a.generate):
        ap.print_help()


if __name__ == "__main__":
    main()
