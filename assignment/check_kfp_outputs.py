"""Verify the outputs of one local KFP DockerRunner execution."""

import argparse
import hashlib
import json
import math
from pathlib import Path


REQUIRED = {
    'ingest': ('raw',),
    'preprocess': ('train_data', 'validation_data', 'preprocessor', 'metadata'),
    'train': ('model', 'training_metrics', 'history'),
    'evaluate': ('metrics', 'report', 'predictions'),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    artifacts = {}
    for stage, filenames in REQUIRED.items():
        for filename in filenames:
            path = run_dir / stage / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f'Missing or empty artifact: {path}')
            artifacts[f'{stage}/{filename}'] = {
                'bytes': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    metadata = json.loads((run_dir / 'preprocess' / 'metadata').read_text())
    training = json.loads((run_dir / 'train' / 'training_metrics').read_text())
    evaluation = json.loads((run_dir / 'evaluate' / 'metrics').read_text())
    if metadata['n_train'] + metadata['n_validation'] != 545:
        raise ValueError('Train and validation counts do not sum to 545')
    if evaluation['n_validation'] != metadata['n_validation']:
        raise ValueError('Evaluation row count disagrees with preprocessing')
    for name in ('mse', 'r2'):
        if not math.isfinite(evaluation[name]) or not math.isclose(
            evaluation[name], training[name], rel_tol=1e-6, abs_tol=1e-8
        ):
            raise ValueError(f'Invalid or mismatched metric: {name}')
    result = {'status': 'passed', 'run_id': run_dir.name,
              'dataset': metadata, 'training_metrics': training,
              'evaluation_metrics': evaluation, 'artifacts': artifacts}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"PASS: {len(artifacts)} artifacts; train={metadata['n_train']}, "
          f"validation={metadata['n_validation']}")
    print(f"MSE={evaluation['mse']:.6f}; R2={evaluation['r2']:.6f}")


if __name__ == '__main__':
    main()
