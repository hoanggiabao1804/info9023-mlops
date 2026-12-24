"""Reload the checkpoint and produce a standalone HTML report."""
import base64
import html
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score

from src.model import MLP


def main():
    output = Path(os.environ['ARTIFACT_DIR'])
    torch.set_num_threads(1)
    checkpoint = torch.load(output / 'model.pt', map_location='cpu', weights_only=True)
    model = MLP(checkpoint['input_size'], checkpoint['hidden_size'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    validation = pd.read_parquet(output / 'validation.parquet')
    features = torch.tensor(validation[checkpoint['feature_columns']].to_numpy(dtype=np.float32))
    actual = validation['target'].to_numpy(dtype=np.float64)
    with torch.no_grad():
        prediction = model(features).numpy().astype(np.float64)
    prediction = prediction * checkpoint['target_std'] + checkpoint['target_mean']
    metrics = {'mse': float(mean_squared_error(actual, prediction)),
               'r2': float(r2_score(actual, prediction)), 'n_validation': len(actual)}
    previous = json.loads((output / 'training_metrics.json').read_text())
    for key in ('mse', 'r2'):
        if not np.isclose(metrics[key], previous[key], rtol=1e-6, atol=1e-8):
            raise ValueError(f'Train/evaluate metrics disagree: {key}')
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
    pd.DataFrame({'actual': actual, 'predicted': prediction, 'residual': actual - prediction}).to_csv(
        output / 'predictions.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(actual, prediction, alpha=0.5)
    low, high = min(actual.min(), prediction.min()), max(actual.max(), prediction.max())
    axes[0].plot([low, high], [low, high], '--', color='black')
    axes[0].set(xlabel='Actual price', ylabel='Predicted price', title='Validation predictions')
    axes[1].hist(actual - prediction, bins=25)
    axes[1].set(xlabel='Actual - predicted', ylabel='Count', title='Residual distribution')
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=140)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    metadata = json.loads((output / 'dataset.json').read_text())
    details = html.escape(json.dumps({'dataset': metadata, 'training': checkpoint['config']}, indent=2))
    report = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Lab 6 evaluation</title>
<style>body{{font-family:system-ui;max-width:1100px;margin:40px auto;padding:20px}}img{{width:100%}}pre{{background:#eee;padding:20px;overflow:auto}}</style>
<h1>Lab 6 — local pipeline evaluation</h1>
<p>Validation samples: {len(actual)} | MSE: {metrics['mse']:.6f} | R²: {metrics['r2']:.6f}</p>
<p>Metrics use original price units. MSE is expressed in squared price units.</p>
<img alt="Actual versus predicted prices and residual histogram" src="data:image/png;base64,{encoded}">
<h2>Dataset and configuration</h2><pre>{details}</pre></html>'''
    (output / 'html.html').write_text(report, encoding='utf-8')
    print(json.dumps(metrics, allow_nan=False), flush=True)
    print(f'Report: {output / "html.html"}', flush=True)


if __name__ == '__main__':
    main()
