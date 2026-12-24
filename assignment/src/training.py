"""Train a CPU MLP and save a portable checkpoint."""
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from src.model import MLP


def main():
    output = Path(os.environ['ARTIFACT_DIR'])
    seed = int(os.environ.get('RANDOM_SEED', '42'))
    epochs = int(os.environ.get('EPOCHS', '50'))
    batch_size = int(os.environ.get('BATCH_SIZE', '32'))
    hidden_size = int(os.environ.get('HIDDEN_SIZE', '64'))
    learning_rate = float(os.environ.get('LEARNING_RATE', '0.001'))
    if min(epochs, batch_size, hidden_size) < 1 or not 0 < learning_rate < float('inf'):
        raise ValueError('Hyperparameters must be positive and finite')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = pd.read_parquet(output / 'train.parquet')
    validation = pd.read_parquet(output / 'validation.parquet')
    columns = train.columns.drop('target').tolist()
    x_train = torch.tensor(train[columns].to_numpy(dtype=np.float32))
    x_val = torch.tensor(validation[columns].to_numpy(dtype=np.float32))
    y_train = train['target'].to_numpy(dtype=np.float64)
    mean, std = float(y_train.mean()), float(y_train.std())
    std = std or 1.0
    y_scaled = torch.tensor((y_train - mean) / std, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_train, y_scaled), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = MLP(len(columns), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for features, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(features)
        average = total / len(train)
        history.append(average)
        print(f'Epoch {epoch + 1:03d}/{epochs}: loss={average:.6f}', flush=True)
    model.eval()
    with torch.no_grad():
        prediction = model(x_val).numpy().astype(np.float64) * std + mean
    metrics = {'mse': float(mean_squared_error(validation['target'], prediction)),
               'r2': float(r2_score(validation['target'], prediction)),
               'n_validation': len(validation)}
    config = {'epochs': epochs, 'batch_size': batch_size, 'hidden_size': hidden_size,
              'learning_rate': learning_rate, 'seed': seed}
    torch.save({'state_dict': model.state_dict(), 'input_size': len(columns),
                'hidden_size': hidden_size, 'target_mean': mean, 'target_std': std,
                'feature_columns': columns, 'config': config}, output / 'model.pt')
    for filename, value in [('training_metrics.json', metrics), ('training_history.json', history)]:
        (output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps(metrics, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
