import os
from pathlib import Path

import pandas as pd
import numpy as np


def main():
    source = Path(os.environ["DATA_FILE"])
    target = os.environ["TARGET_COLUMN"]
    destination = Path(os.environ["ARTIFACT_DIR"])
    destination.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(source)
    if frame.empty or target not in frame.columns:
        raise ValueError(f"Dataset rỗng hoặc thiếu cột mục tiêu: {target}")
    frame[target] = pd.to_numeric(frame[target], errors="raise")
    if not np.isfinite(frame[target].to_numpy(dtype=float)).all():
        raise ValueError("Cột mục tiêu có giá trị thiếu hoặc vô hạn")
    frame.to_parquet(destination / "raw.parquet", index=False)
    print(f"Ingested {len(frame)} rows from {source}", flush=True)


if __name__ == "__main__":
    main()
