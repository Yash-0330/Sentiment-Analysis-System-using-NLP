"""Train an IMDB TF-IDF + Logistic Regression model with a valid test split.

Run locally: python train_model.py
Requires internet for the first IMDB dataset download.
"""
from pathlib import Path
import json
import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from nlp_utils import clean_text

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/"models"

def main():
    dataset=load_dataset("stanfordnlp/imdb")
    train=dataset["train"].shuffle(seed=42).select(range(5000))
    test=dataset["test"].shuffle(seed=42).select(range(1000))
    x_train=list(train["text"])
    y_train=np.asarray(train["label"])
    x_test=list(test["text"])
    y_test=np.asarray(test["label"])
    model=Pipeline([
        ("tfidf",TfidfVectorizer(preprocessor=clean_text,stop_words="english",max_features=5000,ngram_range=(1,2))),
        ("classifier",LogisticRegression(max_iter=1000,random_state=42))
    ])
    # Fit TF-IDF using training samples ONLY. Test data is never fitted.
    model.fit(x_train,y_train)
    predictions=model.predict(x_test)
    metrics={
        "dataset":"stanfordnlp/imdb","random_seed":42,
        "training_rows":len(x_train),"test_rows":len(x_test),
        "accuracy":float(accuracy_score(y_test,predictions)),
        "f1":float(f1_score(y_test,predictions)),
        "confusion_matrix":confusion_matrix(y_test,predictions,labels=[0,1]).tolist()
    }
    OUTPUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,OUTPUT/"sentiment_pipeline.joblib",compress=3)
    (OUTPUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
    print("Saved deployment model to models/sentiment_pipeline.joblib")

if __name__=="__main__":
    main()
