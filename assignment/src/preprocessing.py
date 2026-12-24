"""Split before fitting transformations to keep validation independent."""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    output = Path(os.environ['ARTIFACT_DIR'])
    target = os.environ['TARGET_COLUMN']
    seed = int(os.environ.get('RANDOM_SEED', '42'))
    frame = pd.read_parquet(output / 'raw.parquet')
    features = frame.drop(columns=target)
    if features.empty or len(frame) < 10:
        raise ValueError('Need features and at least 10 rows for train/validation')
    x_train, x_val, y_train, y_val = train_test_split(
        features, frame[target], test_size=0.2, random_state=seed
    )
    numeric = features.select_dtypes(include='number').columns.tolist()
    categorical = [name for name in features.columns if name not in numeric]
    transformer = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                  StandardScaler()), numeric),
        ('categorical', make_pipeline(SimpleImputer(strategy='most_frequent', keep_empty_features=True),
                                      OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical),
    ], sparse_threshold=0)
    train = transformer.fit_transform(x_train)
    validation = transformer.transform(x_val)
    for name, values, labels in [('train', train, y_train), ('validation', validation, y_val)]:
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite features in {name}')
        result = pd.DataFrame(values, columns=[f'feature_{i}' for i in range(values.shape[1])])
        result['target'] = labels.to_numpy(dtype=np.float64)
        result.to_parquet(output / f'{name}.parquet', index=False)
    with (output / 'preprocessor.pkl').open('wb') as handle:
        pickle.dump(transformer, handle)
    metadata = {'dataset': Path(os.environ['DATA_FILE']).name, 'target_column': target,
                'seed': seed, 'n_train': len(train), 'n_validation': len(validation),
                'input_size': train.shape[1]}
    (output / 'dataset.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
