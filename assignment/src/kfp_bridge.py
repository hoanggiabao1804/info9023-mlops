"""Adapt the existing four CLI stages to KFP artifact file paths."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


def transfer(source: Path, destination: str) -> None:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Artifact: {source.name} -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('ingest', 'preprocess', 'train', 'evaluate'))
    parser.add_argument('--csv')
    parser.add_argument('--csv-name', default='Housing.csv')
    parser.add_argument('--target', default='price')
    parser.add_argument('--seed', default='42')
    parser.add_argument('--epochs', default='50')
    parser.add_argument('--batch-size', default='32')
    parser.add_argument('--hidden-size', default='64')
    parser.add_argument('--learning-rate', default='0.001')
    parser.add_argument('--executor-input', required=True)
    parser.add_argument('--executor-output', required=True)
    for name in ('raw', 'train-data', 'validation-data', 'preprocessor', 'metadata',
                 'model', 'training-metrics', 'history', 'metrics', 'report', 'predictions'):
        parser.add_argument(f'--{name}-in')
        parser.add_argument(f'--{name}-out')
    args = parser.parse_args()

    input_names = {
        'raw': 'raw.parquet',
        'train_data': 'train.parquet',
        'validation_data': 'validation.parquet',
        'metadata': 'dataset.json',
        'model': 'model.pt',
        'training_metrics': 'training_metrics.json',
    }
    output_names = {
        'raw': 'raw.parquet',
        'train_data': 'train.parquet',
        'validation_data': 'validation.parquet',
        'preprocessor': 'preprocessor.pkl',
        'metadata': 'dataset.json',
        'model': 'model.pt',
        'training_metrics': 'training_metrics.json',
        'history': 'training_history.json',
        'metrics': 'metrics.json',
        'report': 'html.html',
        'predictions': 'predictions.csv',
    }
    os.environ.update({
        'TARGET_COLUMN': args.target,
        'RANDOM_SEED': args.seed,
        'EPOCHS': args.epochs,
        'BATCH_SIZE': args.batch_size,
        'HIDDEN_SIZE': args.hidden_size,
        'LEARNING_RATE': args.learning_rate,
        'MPLBACKEND': 'Agg',
        'MPLCONFIGDIR': '/tmp/matplotlib',
    })
    with tempfile.TemporaryDirectory(prefix='lab6-kfp-') as temporary:
        work = Path(temporary)
        os.environ['ARTIFACT_DIR'] = str(work)
        os.environ['DATA_FILE'] = args.csv if args.stage == 'ingest' else args.csv_name
        for name, filename in input_names.items():
            value = getattr(args, f'{name}_in')
            if value:
                shutil.copyfile(value, work / filename)
        if args.stage == 'ingest':
            from src.data_ingestion import main as run
        elif args.stage == 'preprocess':
            from src.preprocessing import main as run
        elif args.stage == 'train':
            from src.training import main as run
        else:
            from src.evaluation import main as run
        run()
        for name, filename in output_names.items():
            value = getattr(args, f'{name}_out')
            if value:
                transfer(work / filename, value)
        executor_input = json.loads(args.executor_input)
        destination = Path(args.executor_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({
            'artifacts': executor_input['outputs']['artifacts'],
        }))


if __name__ == '__main__':
    main()
