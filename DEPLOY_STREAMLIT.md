# SentimentIQ: Streamlit deployment

This is a professional Streamlit interface for the original IMDB sentiment project.

## Train the real ML model locally

The original notebook accidentally refitted TF-IDF on the test set, invalidating its reported evaluation. This repository includes a corrected trainer that fits the text vectorizer only on training reviews.

Install dependencies and train:

    python -m pip install -r requirements.txt
    python train_model.py

The first run downloads IMDB. The script creates two artifacts:
- models/sentiment_pipeline.joblib
- models/metrics.json

Add **both** generated artifacts to this repository before deploying predictions. The app deliberately shows a disabled model status rather than faking predictions when the trained artifact is absent. Do not download or load untrusted joblib files.

## Run locally

    python -m streamlit run app.py

## Deploy to Streamlit Community Cloud

1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Choose repository Yash-0330/Sentiment-Analysis-System-using-NLP.
3. Set branch main and main file path app.py.
4. Deploy the app.

The UI will work as a preview without model binaries; live predictions require the saved trained model. The model is intended for English-language IMDB movie reviews and is not validated for all domains or languages.
