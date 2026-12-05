"""Train and evaluate a TF-IDF + Multinomial Naive Bayes spam classifier."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "SMSSpamCollection"
MODEL_DIR = ROOT / "models"

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("Dataset missing. Run: python download_dataset.py")

    df = pd.read_csv(DATA_FILE, sep="\t", header=None,
                     names=["label", "message"], encoding="utf-8")
    df = df.dropna().drop_duplicates(subset="message")
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.20,
        random_state=42, stratify=df["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), min_df=2)),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "dataset_rows_after_cleaning": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_recall": float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_f1": float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "confusion_matrix_labels": ["ham", "spam"],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["ham", "spam"]).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True)
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "spam_classifier.joblib")
    (MODEL_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("\nModel saved to models/spam_classifier.joblib")

if __name__ == "__main__":
    main()
