"""Collect the 54 D32 checkpoints and all logs on GX10 after the last evaluation.

Run from the same nano/ working directory as training. Pass the output root.
Four model logs are collected for every level and seed. D64 checkpoints remain
in their original locations and their SHA-256 digests are verified on GX10.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def archive(root):
    items = sorted((root/'eval').glob('*.json'))
    assert len(items) == 72
    with tarfile.open(root/'runs.tar', 'w') as tar:
        for path in items:
            r = json.loads(path.read_text())
            model, level, seed = r['model'], r['level'], r['seed']
            assert model in ('k1','k2','nano32','nano64') and level in {f'l{i}' for i in range(6)} and seed in (1,2,3)
            key = f'{level}_s{seed}'
            assert path.stem == f'{model}_{key}'
            checkpoint = Path(r['checkpoint']).resolve()
            assert checkpoint.is_relative_to(Path.cwd().resolve())
            assert checkpoint.name in ('epoch30.pt','model.pt')
            metrics = checkpoint.parent/'metrics.jsonl'
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == r['sha256']
            assert hashlib.sha256(metrics.read_bytes()).hexdigest() == r['log_sha256']
            for f in [metrics] + ([checkpoint] if model != 'nano64' else []):
                tar.add(f, arcname=f'runs/{model}/{key}/{f.name}',recursive=False)
            if model.startswith('k'):
                tar.add(checkpoint.parent/'config.json',arcname=f'runs/{model}/{key}/config.json',recursive=False)
    print('Verified 72 checkpoints, wrote',root/'runs.tar')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    archive(p.parse_args().root)
