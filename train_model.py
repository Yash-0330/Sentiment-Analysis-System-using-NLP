
import re
import json
import joblib
from pathlib import Path

from datasets import load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# STEP 1: Create model directory
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

# STEP 2: Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# STEP 3: Load IMDB dataset
print("Loading IMDB dataset...")

dataset = load_dataset("stanfordnlp/imdb")

train = dataset["train"].shuffle(seed=42).select(range(5000))
test = dataset["test"].shuffle(seed=42).select(range(1000))

X_train = [clean_text(text) for text in train["text"]]
X_test = [clean_text(text) for text in test["text"]]

y_train = train["label"]
y_test = test["label"]

# STEP 4: Build ML pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# STEP 5: Train model
print("Training sentiment model...")

pipeline.fit(X_train, y_train)

# STEP 6: Evaluate model
print("Evaluating model...")

y_pred = pipeline.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).tolist(),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "classification_report": classification_report(
        y_test, y_pred,
        target_names=["Negative", "Positive"],
        output_dict=True
    )
}

# STEP 7: Save trained model
joblib.dump(
    pipeline,
    MODEL_DIR / "sentiment_pipeline.joblib"
)

# STEP 8: Save evaluation metrics
with open(
    MODEL_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

# STEP 9: Display results
print("\nModel trained successfully!")
print(f"Accuracy: {metrics['accuracy']:.2%}")
print(f"Precision: {metrics['precision']:.2%}")
print(f"Recall: {metrics['recall']:.2%}")
print(f"F1 Score: {metrics['f1_score']:.2%}")

print("\nModel and metrics saved successfully!")

