"""Exercise all download paths offline using small fixtures."""
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_data import ALL_TASKS, CNO_TASKS, expected, fetch


def test_download():
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        def mock_hf(repo, remote, repo_type, local_dir):
            file = Path(local_dir) / Path(remote).name
            if file.suffix == '.npy':
                np.save(file, np.zeros((2, 2)))
            else:
                file.write_bytes(b'MATLAB' + bytes(256))
            return file
        def mock_zip(url, part):
            with zipfile.ZipFile(part, 'w') as z:
                for spec in CNO_TASKS.values():
                    for name in spec[:2]:
                        z.writestr('data/' + name, bytes.fromhex('894844460d0a1a0a') + bytes(256))
                z.writestr('../other', 'ignore')
        assert len(ALL_TASKS) == 13
        assert len({f for t in ALL_TASKS for f in expected(t)}) == 26
        with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(hf_hub_download=mock_hf)}), patch('urllib.request.urlretrieve',mock_zip):
            fetch(out, ALL_TASKS)
        fetch(out, ALL_TASKS, check=True)
        (out/expected('ns')[0]).write_bytes(b'broken')
        try:
            fetch(out, ['ns'], check=True)
        except SystemExit as exc:
            assert expected('ns')[0] in str(exc)
        else:
            raise AssertionError('Damaged file passed verification')


if __name__ == '__main__':
    test_download()
