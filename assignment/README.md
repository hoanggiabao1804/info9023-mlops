# Lab 4: Flask ML API

The API trains a small decision tree on the Iris dataset bundled with
scikit-learn. No dataset download or model file is required. Dependencies are
managed with `pyproject.toml` and `uv.lock`; `requirements.txt` is exported
from that lockfile for the lab submission. Prediction history is kept in memory
and resets when the application restarts.

## Run with Docker

From the repository root:

```bash
docker build -t lab4-ml-api:local ./assignment
docker run --rm -d --name lab4-ml-api -p 9090:8080 lab4-ml-api:local
```

Test all four routes:

```bash
curl http://localhost:9090/
curl -i -X POST http://localhost:9090/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
curl http://localhost:9090/past_predictions
curl -i -X PUT http://localhost:9090/past_predictions/1 \
  -H 'Content-Type: application/json' \
  -d '{"features": [6.7, 3.0, 5.2, 2.3]}'
```

`features` contains sepal length, sepal width, petal length, and petal width,
in that order. The POST response includes an `id`, an integer `prediction`,
and a `species` name. Use that `id` in the PUT URL to update the saved entry.
Invalid input returns HTTP 400; an unknown ID returns HTTP 404.

Stop the container with `docker stop lab4-ml-api`.

## Run locally with uv

From `assignment/`:

```bash
uv sync --locked
uv run --locked python app.py
```

The local server listens on port 8080. Run the same requests above with port
`8080` instead of `9090`.

After changing dependencies, regenerate the submission file from the lockfile:

```bash
uv export --locked --no-dev --no-hashes --no-emit-project \
  --output-file requirements.txt
```
