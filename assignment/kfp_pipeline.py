"""Compile and run the four-stage Housing pipeline with KFP v2 DockerRunner."""

import argparse
import json
import shutil
from pathlib import Path

from kfp import compiler, dsl, local
from kfp.dsl import Artifact, Dataset, HTML, Input, Model, Output

IMAGE = 'lab6-pipeline:local'
HERE = Path(__file__).resolve().parent


@dsl.container_component
def ingest(csv_path: str, target: str, raw: Output[Dataset]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=['python', '-m', 'src.kfp_bridge'],
        args=['ingest', '--csv', csv_path, '--target', target, '--raw-out', raw.path,
              '--executor-input', dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
              '--executor-output', dsl.PIPELINE_TASK_EXECUTOR_OUTPUT_PATH_PLACEHOLDER],
    )


@dsl.container_component
def preprocess(raw: Input[Dataset], target: str, csv_name: str, seed: int,
               train_data: Output[Dataset], validation_data: Output[Dataset],
               preprocessor: Output[Artifact], metadata: Output[Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=['python', '-m', 'src.kfp_bridge'],
        args=['preprocess', '--raw-in', raw.path, '--target', target,
              '--csv-name', csv_name, '--seed', seed,
              '--train-data-out', train_data.path,
              '--validation-data-out', validation_data.path,
              '--preprocessor-out', preprocessor.path, '--metadata-out', metadata.path,
              '--executor-input', dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
              '--executor-output', dsl.PIPELINE_TASK_EXECUTOR_OUTPUT_PATH_PLACEHOLDER],
    )


@dsl.container_component
def train(train_data: Input[Dataset], validation_data: Input[Dataset], seed: int,
          epochs: int, batch_size: int, hidden_size: int, learning_rate: float,
          model: Output[Model], training_metrics: Output[Artifact],
          history: Output[Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=['python', '-m', 'src.kfp_bridge'],
        args=['train', '--train-data-in', train_data.path,
              '--validation-data-in', validation_data.path, '--seed', seed,
              '--epochs', epochs, '--batch-size', batch_size,
              '--hidden-size', hidden_size, '--learning-rate', learning_rate,
              '--model-out', model.path, '--training-metrics-out', training_metrics.path,
              '--history-out', history.path,
              '--executor-input', dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
              '--executor-output', dsl.PIPELINE_TASK_EXECUTOR_OUTPUT_PATH_PLACEHOLDER],
    )


@dsl.container_component
def evaluate(validation_data: Input[Dataset], model: Input[Model],
             metadata: Input[Artifact], training_metrics: Input[Artifact],
             metrics: Output[Artifact], report: Output[HTML],
             predictions: Output[Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=['python', '-m', 'src.kfp_bridge'],
        args=['evaluate', '--validation-data-in', validation_data.path,
              '--model-in', model.path, '--metadata-in', metadata.path,
              '--training-metrics-in', training_metrics.path,
              '--metrics-out', metrics.path, '--report-out', report.path,
              '--predictions-out', predictions.path,
              '--executor-input', dsl.PIPELINE_TASK_EXECUTOR_INPUT_PLACEHOLDER,
              '--executor-output', dsl.PIPELINE_TASK_EXECUTOR_OUTPUT_PATH_PLACEHOLDER],
    )


@dsl.pipeline(name='housing-local-kfp-v2')
def housing_pipeline(csv_path: str, csv_name: str = 'Housing.csv', target: str = 'price',
                     seed: int = 42, epochs: int = 50, batch_size: int = 32,
                     hidden_size: int = 64, learning_rate: float = 0.001):
    raw = ingest(csv_path=csv_path, target=target)
    prepared = preprocess(raw=raw.outputs['raw'], target=target,
                          csv_name=csv_name, seed=seed)
    trained = train(train_data=prepared.outputs['train_data'],
                    validation_data=prepared.outputs['validation_data'],
                    seed=seed, epochs=epochs, batch_size=batch_size,
                    hidden_size=hidden_size, learning_rate=learning_rate)
    evaluate(validation_data=prepared.outputs['validation_data'],
             model=trained.outputs['model'], metadata=prepared.outputs['metadata'],
             training_metrics=trained.outputs['training_metrics'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--csv', type=Path, default=HERE / 'data' / 'Housing.csv')
    parser.add_argument('--output-root', type=Path, default=HERE / 'kfp_runs')
    parser.add_argument('--spec', type=Path, default=HERE / 'houseprice_pipeline.json')
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(housing_pipeline, package_path=str(args.spec))
    print(f'Compiled KFP v2 spec: {args.spec}', flush=True)
    if args.compile_only:
        return
    if not args.csv.is_file():
        parser.error(f'Missing Housing.csv: {args.csv}')
    args.output_root.mkdir(parents=True, exist_ok=True)
    input_dir = args.output_root.resolve() / 'input'
    input_dir.mkdir(exist_ok=True)
    local_csv = input_dir / args.csv.name
    if args.csv.resolve() != local_csv:
        shutil.copyfile(args.csv, local_csv)
    local.init(runner=local.DockerRunner(), pipeline_root=str(args.output_root.resolve()))
    task = housing_pipeline(csv_path=str(local_csv), csv_name=args.csv.name,
                            target='price', epochs=args.epochs)
    print(f'KFP local run completed: {task}', flush=True)
    print(json.dumps({'pipeline_root': str(args.output_root.resolve()),
                      'spec': str(args.spec.resolve())}), flush=True)


if __name__ == '__main__':
    main()
