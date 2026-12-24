"""Train and evaluate an Iris classifier using scikit-learn's bundled dataset."""

import argparse
import pickle
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an Iris classifier")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model.pkl"),
        help="Path to save the trained model (default: model.pkl)",
    )
    args = parser.parse_args()

    dataset = load_iris()
    features_train, features_test, labels_train, labels_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(features_train, labels_train)

    predictions = model.predict(features_test)
    print(f"Model accuracy: {accuracy_score(labels_test, predictions):.2f}")
    print("\nClassification report:")
    print(classification_report(labels_test, predictions, target_names=dataset.target_names))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output_file:
        pickle.dump(model, output_file)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
