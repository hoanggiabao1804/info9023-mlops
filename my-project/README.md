# Lab 3: train an Iris model with Docker and uv

`train.py` uses the Iris dataset bundled with scikit-learn, so there is no CSV to
download. Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.

From the `my-project` directory, build and run the image:

```bash
docker build -t lab3-iris:local .
docker run --rm lab3-iris:local
```

The container prints accuracy and a classification report. To keep `model.pkl`
on your computer, mount an output directory and run the training script with
`--output`:

```bash
mkdir -p artifacts
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$(pwd)/artifacts,dst=/artifacts" \
  lab3-iris:local python train.py --output /artifacts/model.pkl
ls -lh artifacts/model.pkl
```

`artifacts/` is generated locally and should not be committed. For a host run,
use `uv sync --locked` followed by `uv run --locked python train.py`.
