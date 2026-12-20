#!/usr/bin/env python3
"""Train + test one neural operator on one benchmark task (same protocol for every model).

  python train.py --task darcy --model alro --compile --amp
  python train.py --task ns    --model alro  --compile --amp
  python train.py --task airfoil --model alro          # Geo-FNO / Transolver structured-mesh suite
  python train.py --task poisson --model alro          # CNO representative-benchmark suite
  python train.py --list                               # all tasks
  python train.py --task darcy --model alro --synthetic --grid 32 --epochs 30   # no download needed

Tasks: darcy, ns (FNO); airfoil, pipe, plasticity (Geo-FNO/Transolver); poisson, wave, allen_cahn,
transport_smooth, transport_disc, shear_layer, cno_darcy, cno_airfoil (CNO).
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from alro.tasks import get_task, ALL_TASKS
from alro.model import build_for_task


def _apply_mask(p, y, m):
    """Masked cells (m == 0) are set to 1 in both prediction and target, as in the CNO airfoil benchmark."""
    if m is None:
        return p, y
    keep = m > 0
    return torch.where(keep, p, torch.ones_like(p)), torch.where(keep, y, torch.ones_like(y))


def rel_l2(pred, y):
    return (pred - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-12)


def rel_l1(pred, y):
    return (pred - y).flatten(1).abs().mean(1) / y.flatten(1).abs().mean(1).clamp_min(1e-12)


@torch.no_grad()
def evaluate(model, x, y, m, ynorm, bs, device, amp):
    """Errors in the task's metric space (physical units, or CNO's normalisation for the CNO suite)."""
    model.eval(); l2, l1 = [], []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(device), y[i:i + bs].to(device)
        mb = m[i:i + bs].to(device) if m is not None else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            p = model(xb)
        p, t = _apply_mask(ynorm.dec(p.float()), ynorm.dec(yb), mb)
        l2.append(rel_l2(p, t)); l1.append(rel_l1(p, t))
    l2, l1 = torch.cat(l2), torch.cat(l1)
    return {"rel_l2": l2.mean().item(), "rel_l2_median": l2.median().item(), "rel_l1_median_pct": 100 * l1.median().item()}


@torch.no_grad()
def eval_rollout(model, traj, coords, t_in, ynorm, bs, device, amp):
    """traj: normalised [N,T,H,W]. Feed t_in true frames, then predict the remaining frames autoregressively.
    Reports the per-step relative L2 (averaged over steps and at the last step) and the relative L2 of the
    whole predicted trajectory (the metric used by Transolver and the Neural-Solver-Library)."""
    model.eval(); T = traj.shape[1]; per_step, traj_err = [], []
    for i in range(0, len(traj), bs):
        tr = traj[i:i + bs].to(device)
        c = coords.to(device)[None].expand(len(tr), -1, -1, -1)
        hist, errs, preds = tr[:, :t_in], [], []
        for t in range(t_in, T):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                p = model(torch.cat([hist, c], 1)).float()
            errs.append(rel_l2(ynorm.dec(p), ynorm.dec(tr[:, t:t + 1]))); preds.append(p)
            hist = torch.cat([hist[:, 1:], p], 1)
        per_step.append(torch.stack(errs, 1))
        traj_err.append(rel_l2(ynorm.dec(torch.cat(preds, 1)), ynorm.dec(tr[:, t_in:])))
    ps = torch.cat(per_step).mean(0)
    return {"rollout_rel_l2": ps.mean().item(), "final_rel_l2": ps[-1].item(),
            "trajectory_rel_l2": torch.cat(traj_err).mean().item(), "per_step": [round(v, 6) for v in ps.tolist()]}


def model_kwargs(a):
    if a.model == "alro":
        return dict(width=a.width or 128, blocks=a.blocks or 8, groups=a.groups, group_ch=a.group_ch, patch=a.patch, stream=not a.branch,
                    transport=not getattr(a, "no_transport", False))
    return dict(width=a.width)


def load_task_from_args(a):
    allowed = {"darcy": ("ntrain", "nval", "ntest"), "ns": ("ntrain", "nval", "ntest"), "airfoil": ("ntrain", "nval", "ntest"),
               "pipe": ("ntrain", "nval", "ntest"), "plasticity": ("ntrain", "ntest")}.get(a.task, ("ntrain",))
    kw = {k: getattr(a, k) for k in allowed if getattr(a, k) is not None}
    if a.task in ("darcy", "ns") and a.synthetic:
        kw["grid"] = a.grid
    if a.task == "darcy" and not a.synthetic and getattr(a, "test_stride", None):
        kw["test_stride"] = a.test_stride
    D = get_task(a.task, a.data_dir, a.synthetic, **kw)
    if getattr(a, "boundary", None):
        D["boundary"] = a.boundary
    return D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", "--pde", dest="task", choices=ALL_TASKS)
    ap.add_argument("--list", action="store_true", help="list the tasks and exit")
    ap.add_argument("--model", choices=["alro"], default="alro")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--synthetic", action="store_true", help="darcy/ns only: built-in generator instead of the benchmark files")
    ap.add_argument("--grid", type=int, default=64, help="synthetic only")
    ap.add_argument("--ntrain", type=int, default=None)
    ap.add_argument("--nval", type=int, default=None)
    ap.add_argument("--ntest", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="default: task-specific")
    ap.add_argument("--batch", type=int, default=None, help="default: task-specific")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for convolutions (line solves stay FP32)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (recommended on GPU)")
    ap.add_argument("--compile-mode", default="default", help="e.g. 'max-autotune-no-cudagraphs' or 'reduce-overhead'")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # ALRO-Fast architecture
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--group-ch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--boundary", choices=["periodic", "dirichlet", "neumann"], default=None,
                    help="override the task's boundary type (affects ALRO line systems)")
    ap.add_argument("--solver", default="pcr", choices=["pcr", "dense"], help="line-solve backend (same math)")
    ap.add_argument("--branch", action="store_true", help="ablation: resolvents in a side branch instead of on the residual stream")
    ap.add_argument("--no-transport", action="store_true", help="ablation: drop the skew transport term (time-dependent tasks)")
    a = ap.parse_args()
    if a.list or not a.task:
        from alro.tasks import SUITES
        for s, ts in SUITES.items(): print(f"{s:11s} {' '.join(ts)}")
        return

    torch.manual_seed(a.seed)
    from alro import solver as _solver
    _solver.set_backend(a.solver)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out = a.out or f"runs/{a.task}_{a.model}_seed{a.seed}"
    os.makedirs(out, exist_ok=True); os.makedirs(a.data_dir, exist_ok=True)

    D = load_task_from_args(a)
    epochs, batch = a.epochs or D["epochs"], a.batch or D["batch"]
    xtr, ytr, mtr = D["train"]; ynorm = D["ynorm"]
    model = build_for_task(a.model, D, **model_kwargs(a)).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    nval = len(D["val"][0]) if D["val"] is not None else 0
    print(f"{a.model} on {a.task} ({D.get('info', '')}): {nparam:,} parameters | grid {D['grid']} | in {D['in_ch']} out {D['out_ch']} "
          f"| train {len(xtr)} val {nval} test {len(D['test'][0])} | {epochs} epochs, batch {batch} | {device}", flush=True)
    run = torch.compile(model, mode=a.compile_mode, dynamic=False) if a.compile else model
    if device.type == "cuda" and xtr.numel() * 4 < 4e9:            # keep the training set on the GPU
        xtr, ytr = xtr.to(device), ytr.to(device)
        mtr = mtr.to(device) if mtr is not None else None

    decay = [p for n, p in model.named_parameters() if p.dim() > 1]
    no_decay = [p for n, p in model.named_parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    steps_per_epoch = math.ceil(len(xtr) / batch)
    total, warm = epochs * steps_per_epoch, min(500, epochs * steps_per_epoch // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    amp = a.amp and device.type == "cuda"
    ebs = 4 * batch
    best, log, t0 = float("inf"), [], time.time()
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(xtr), device=xtr.device); tl, te = 0.0, time.time()
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            xb, yb = xtr[idx].to(device, non_blocking=True), ytr[idx].to(device, non_blocking=True)
            mb = mtr[idx].to(device) if mtr is not None else None
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                p = run(xb)
            p = p.float()
            if D["loss"] == "mse":                                   # time stepping: one-step MSE in normalised units
                loss = F.mse_loss(p, yb)
            else:                                                     # static operators: relative L2 in metric space
                loss = rel_l2(*_apply_mask(ynorm.dec(p), ynorm.dec(yb), mb)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.detach() * len(idx)
        val = evaluate(run, *D["val"], ynorm, ebs, device, amp)["rel_l2"] if D["val"] is not None else float("nan")
        rec = {"epoch": ep, "train_loss": float(tl) / len(xtr), "val_rel_l2": val, "epoch_s": time.time() - te}
        log.append(rec)
        if D["val"] is None or val < best:                            # no validation set: keep the last epoch
            best = val if D["val"] is not None else best
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep, "val": val}, f"{out}/best.pt")
        if ep % max(1, epochs // 50) == 0 or ep == 1:
            print(f"ep {ep:4d}  train {rec['train_loss']:.6f}  val_relL2 {val:.6f}  best {best:.6f}  {rec['epoch_s']:.1f}s/ep", flush=True)

    ck = torch.load(f"{out}/best.pt", map_location=device); model.load_state_dict(ck["model"])
    test = evaluate(model, *D["test"], ynorm, ebs, device, amp)
    res = {"model": a.model, "pde": a.task, "params": nparam, "seed": a.seed, "best_epoch": ck["epoch"], "best_val_rel_l2": ck["val"],
           "test_rel_l2": test["rel_l2"], "test": test, "train_time_s": time.time() - t0,
           "mean_epoch_s": sum(r["epoch_s"] for r in log) / len(log)}
    for k, (x, y, m) in D["extra_tests"].items():                   # e.g. out-of-distribution test sets
        res[k] = evaluate(model, x, y, m, ynorm, ebs, device, amp)
    if D["mode"] == "dynamic" and "test_traj" in D:
        res["test_rollout"] = eval_rollout(model, D["test_traj"], D["coords"], D["t_in"], ynorm, ebs, device, amp)
    json.dump({"result": res, "log": log}, open(f"{out}/result.json", "w"), indent=1)
    print("FINAL", json.dumps(res))


if __name__ == "__main__":
    main()
