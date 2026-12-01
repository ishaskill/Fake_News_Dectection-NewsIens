from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fake_news.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain exactly the required columns: text and label.")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[(df["text"].str.len() > 0) & (df["label"].isin(["FAKE", "REAL"]))]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    counts = df["label"].value_counts()
    print("\nDataset summary")
    print(df["label"].value_counts())
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("Need at least two examples of both FAKE and REAL labels.")
    if len(df) < 20:
        print("WARNING: Very small dataset. Model performance will not be reliable.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.25,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    labels = ["FAKE", "REAL"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    metrics = {
        "accuracy": float(accuracy),
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
        "class_distribution": {k: int(v) for k, v in counts.to_dict().items()},
        "classification_report": report,
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
    }

    joblib.dump(pipeline, MODEL_DIR / "fake_news_pipeline.joblib")
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(f"\nAccuracy on held-out test set: {accuracy:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; FAKE, REAL):")
    print(matrix)
    print("\nSaved model to models/fake_news_pipeline.joblib")
    print("Saved metrics to models/metrics.json")

if __name__ == "__main__":
    main()
