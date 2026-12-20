"""Run a small forward/backward training cycle and reload its checkpoint on CPU."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def run():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        def call(*args):
            subprocess.run([sys.executable, *args], cwd=Path(__file__).parent, check=True)
        call('train.py','--task','darcy','--synthetic','--device','cpu','--grid','16',
             '--epochs','1','--batch','2','--ntrain','8','--nval','2','--ntest','2',
             '--blocks','2','--groups','4','--group-ch','4','--width','32',
             '--out',out,'--data-dir',out/'data')
        call('test.py',out/'best.pt','--device','cpu','--out',out/'eval.json')
        train = json.loads((out/'result.json').read_text())
        test = json.loads((out/'eval.json').read_text())
        assert math.isfinite(test['test']['rel_l2'])
        assert math.isclose(train['result']['test_rel_l2'],test['test']['rel_l2'],rel_tol=1e-5)
        print('Checkpoint reload passed.')

if __name__ == '__main__':
    run()
