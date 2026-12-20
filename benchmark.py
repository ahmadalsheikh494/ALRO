"""Run ALRO on a task list. Use a fresh output root when changing the protocol."""
import argparse
import subprocess
import sys
from pathlib import Path
from alro.tasks import ALL_TASKS
from download_data import fetch

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="runs")
    p.add_argument("--download", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.dry_run:
        fetch(a.data_dir,a.tasks,check=not a.download)
    for task in a.tasks:
        for seed in a.seeds:
            out = Path(a.out)/f"{task}_alro_seed{seed}"
            if (out/'result.json').is_file() and (out/'best.pt').is_file():
                print("Skipping completed run",out)
                continue
            cmd = [sys.executable,str(Path(__file__).with_name("train.py")),"--task",task,
                   "--seed",str(seed),"--out",str(out),"--data-dir",a.data_dir]
            if a.amp: cmd.append("--amp")
            if a.compile: cmd.append("--compile")
            print(subprocess.list2cmdline(cmd),flush=True)
            if not a.dry_run:
                subprocess.run(cmd,check=True)

if __name__ == "__main__":
    main()
