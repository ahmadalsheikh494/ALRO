#!/usr/bin/env python3
"""Re-evaluate a trained checkpoint on its task's test set(s) and time inference.

  python test.py runs/darcy_alro_seed42/best.pt
  python test.py runs/ns_alro_seed42/best.pt          # also the 10-step autoregressive rollout
  python test.py runs/poisson_alro_seed42/best.pt     # also the out-of-distribution test set
  python test.py runs/darcy_alro_seed42/best.pt --test-stride 3 --out runs/darcy_alro_seed42/res141.json
                                                      # Darcy trained at 85x85, tested at 141x141 (2: 211, 1: 421)
"""
import argparse, json, time
from types import SimpleNamespace
import torch
from alro.model import build_for_task
from train import evaluate, eval_rollout, load_task_from_args, model_kwargs


class Resampled(torch.nn.Module):
    """Run a model at its training grid whatever the input resolution: resample in, predict, resample out."""
    def __init__(self, net, grid):
        super().__init__(); self.net, self.grid = net, tuple(grid)

    def forward(self, x):
        import torch.nn.functional as F
        H, W = x.shape[-2:]
        if (H, W) == self.grid:
            return self.net(x)
        y = self.net(F.interpolate(x, size=self.grid, mode="bilinear", align_corners=True))
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ntest", type=int, default=None, help="override the number of test samples (e.g. 200 for Darcy)")
    ap.add_argument("--test-stride", type=int, default=None, help="Darcy: test resolution 421/stride (+1)")
    ap.add_argument("--out", default=None, help="also write the result JSON here")
    ap.add_argument("--resample", action="store_true",
                    help="at a test resolution different from training: resample the input to the training grid and the "
                         "prediction back (bilinear, align_corners=True) - the same mechanism CNO uses internally")
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    A = dict(ck["args"])
    A.setdefault("task", A.get("pde"))
    if "stream" in A and "branch" not in A:                         # checkpoints from the first package version
        A["branch"] = not A["stream"]
    A = SimpleNamespace(**{"ntrain": None, "nval": None, "ntest": None, "branch": False, "boundary": None, **A})
    if a.ntest: A.ntest = a.ntest
    A.test_stride = a.test_stride
    from alro import solver as _solver
    _solver.set_backend(getattr(A, "solver", "pcr"))
    D = load_task_from_args(A)
    model = build_for_task(A.model, D, **model_kwargs(A)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    if a.resample:
        model = Resampled(model, D["grid"]).to(dev).eval()
    res = {"model": A.model, "task": A.task, "epoch": ck["epoch"], "ckpt": a.ckpt, "resampled": a.resample, "test_grid": list(D["test"][0].shape[-2:]),
           "ntest": len(D["test"][0]), "test": evaluate(model, *D["test"], D["ynorm"], a.batch, dev, False)}
    for k, (x, y, m) in D["extra_tests"].items():
        res[k] = evaluate(model, x, y, m, D["ynorm"], a.batch, dev, False)
    with torch.no_grad():                                           # latency for one batch
        xb = D["test"][0][:a.batch].to(dev)
        for _ in range(3): model(xb)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); model(xb)
        if dev.type == "cuda": torch.cuda.synchronize()
        res["infer_ms_per_batch"] = 1000 * (time.perf_counter() - t); res["batch"] = len(xb)
    if D["mode"] == "dynamic" and "test_traj" in D:
        res["rollout"] = eval_rollout(model, D["test_traj"], D["coords"], D["t_in"], D["ynorm"], a.batch, dev, False)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
