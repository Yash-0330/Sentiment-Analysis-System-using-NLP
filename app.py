"""SentimentIQ AI — Streamlit dashboard for the trained IMDB NLP pipeline."""

import hashlib
import json
import re
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SentimentIQ AI", page_icon="💬", layout="wide", initial_sidebar_state="expanded")

# Only presentation styles: no rules hide Streamlit's dashboard or widgets.
st.markdown("""
<style>
.siq-hero {background:linear-gradient(120deg,#101d38 0%,#203c64 65%,#125b68 100%);border:1px solid #355c78;border-radius:20px;padding:28px 30px;margin:0 0 16px;color:#fff;}
.siq-hero .eyebrow {color:#9de8e3;font-size:12px;font-weight:700;letter-spacing:1.6px;margin:0 0 8px;}
.siq-hero h1 {color:#fff!important;font-size:36px;line-height:1.2;margin:0;padding:0;}
.siq-hero p {color:#e0edfa;font-size:15px;line-height:1.6;margin:10px 0 0;}
[data-testid="stMetric"] {border:1px solid rgba(125,145,175,.35);border-radius:14px;padding:14px 16px;background:rgba(103,125,155,.07);}
[data-testid="stSidebar"] {border-right:1px solid rgba(125,145,175,.25);}
.stButton button,.stDownloadButton button {border-radius:9px;min-height:42px;}
.siq-result {border-radius:14px;padding:20px 22px;margin-bottom:14px;border:1px solid;}
.siq-result h2 {font-size:25px;margin:0;padding:0;color:inherit!important;}
.siq-result p {margin:8px 0 0;color:inherit!important;}
.siq-positive {background:#e9f8f0;color:#145c39;border-color:#a4d8b8;}
.siq-negative {background:#fff0f1;color:#a5263c;border-color:#eab0bb;}
.siq-muted {background:#eef3fa;color:#344966;border-color:#c4d2e5;}
@media(max-width:640px){.siq-hero{padding:20px}.siq-hero h1{font-size:29px}}
</style>
""", unsafe_allow_html=True)

try:
    import joblib
    import numpy as np
    import pandas as pd
except ImportError as exc:
    st.title("SentimentIQ AI")
    st.error(f"Dependency missing: {exc}")
    st.code("python -m pip install streamlit pandas numpy scikit-learn joblib", language="powershell")
    st.stop()

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
EXAMPLES = {
    "Positive": "An absolutely wonderful movie. The acting was brilliant, the story was engaging, and I loved every minute of it.",
    "Negative": "This movie was terribly boring. The story was confusing, the acting was awful, and it was a complete waste of time.",
    "Mixed": "The performances were impressive, but the story was slow and the ending was disappointing.",
}
MAX_BATCH_ROWS = 10000
MAX_TEXT_LENGTH = 20000


def clean_text(text):
    """Exactly the same external preprocessing as the supplied train_model.py."""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner=False)
def load_model(path, version):
    pipeline = joblib.load(path)  # Only load this project's trusted local artifact.
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ValueError("The model must support predict_proba().")
    if set(pipeline.classes_) != {0, 1}:
        raise ValueError("Expected sentiment classes 0 (negative) and 1 (positive).")
    return pipeline


def get_model():
    try:
        if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
            return None, None, "Trained model file is missing or empty."
        version = (MODEL_PATH.stat().st_mtime_ns, MODEL_PATH.stat().st_size)
        return load_model(str(MODEL_PATH), version), version, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def get_metrics():
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data, None
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def pct(value):
    try:
        number = float(value)
        return f"{number:.2%}" if np.isfinite(number) and 0 <= number <= 1 else "N/A"
    except (ValueError, TypeError):
        return "N/A"


def sample_count(value):
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError, OverflowError):
        return "N/A"


def predict_texts(model, texts):
    processed = [clean_text(text) for text in texts]
    labels = model.predict(processed)
    probabilities = model.predict_proba(processed)
    classes = list(model.classes_)
    return labels, probabilities[:, classes.index(0)], probabilities[:, classes.index(1)]


def performance_cards(metrics):
    columns = st.columns(4)
    for column, label, key in zip(columns, ["Test accuracy", "Precision", "Recall", "F1 score"], ["accuracy", "precision", "recall", "f1"]):
        value = metrics.get(key, metrics.get("f1_score") if key == "f1" else None)
        column.metric(label, pct(value))


def setup_notice(model_error):
    st.warning("Live predictions are unavailable. The rest of the dashboard is accessible.")
    with st.expander("Model setup / troubleshooting", expanded=True):
        st.write(model_error)
        st.write("Place the trained sentiment_pipeline.joblib and metrics.json files inside the models folder next to app.py.")
        st.caption("If the trained model does not exist, run the following commands once. Do not retrain a working model.")
        st.code("python -m pip install datasets scikit-learn joblib\npython train_model.py", language="powershell")
        st.caption("If loading fails after copying an existing model, use the scikit-learn version used during training.")


def set_example(name):
    st.session_state["review_input"] = EXAMPLES[name]
    st.session_state.pop("single_prediction", None)


def reset_review():
    st.session_state["review_input"] = ""
    st.session_state.pop("single_prediction", None)


def render_explanation(model, original):
    """Show only terms present in the review; not a causal explanation."""
    try:
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]
        vector = vectorizer.transform([clean_text(original)]).tocoo()
        coefficients = classifier.coef_[0]
        if list(classifier.classes_) != [0, 1]:
            return
        names = vectorizer.get_feature_names_out()
        items = [(str(names[i]), float(v * coefficients[i])) for i, v in zip(vector.col, vector.data)]
        items = sorted(items, key=lambda item: abs(item[1]), reverse=True)[:8]
        if not items:
            st.caption("No known model vocabulary was found in this text.")
            return
        table = pd.DataFrame(items, columns=["Term", "Score contribution"])
        table["Direction"] = np.where(table["Score contribution"] >= 0, "Positive", "Negative")
        table["Score contribution"] = table["Score contribution"].round(4)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("Largest signed TF-IDF × logistic-regression coefficient contributions. These are model signals, not causal explanations.")
    except Exception:
        st.caption("Term-level explanation is not available for this model.")


def render_analyzer(model, version, metrics):
    performance_cards(metrics)
    st.write("")
    st.subheader("Analyze a review")
    st.caption("Write an English movie review or try an example, then analyze it with your trained NLP model.")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("**Try an example**")
        examples = st.columns(3)
        for column, name in zip(examples, EXAMPLES):
            column.button(name, key=f"example_{name}", use_container_width=True, on_click=set_example, args=(name,))
        if "review_input" not in st.session_state:
            st.session_state["review_input"] = ""
        review = st.text_area("Your review", key="review_input", height=200, max_chars=MAX_TEXT_LENGTH,
                              placeholder="Type or paste a review here...")
        st.caption(f"{len(review.split())} words · {len(review):,} / {MAX_TEXT_LENGTH:,} characters")
        analyze_col, reset_col = st.columns([3, 1])
        analyze = analyze_col.button("Analyze sentiment", type="primary", use_container_width=True, disabled=model is None)
        reset_col.button("Clear", use_container_width=True, on_click=reset_review)
        if analyze:
            st.session_state.pop("single_prediction", None)
            if not clean_text(review):
                st.warning("Please enter a meaningful English review before analyzing.")
            else:
                try:
                    with st.spinner("Analyzing review..."):
                        labels, negative, positive = predict_texts(model, [review])
                        st.session_state["single_prediction"] = (review, version, int(labels[0]), float(negative[0]), float(positive[0]))
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
    with right:
        st.markdown("**Analysis result**")
        result = st.session_state.get("single_prediction")
        if model is None or not result or result[0] != review or result[1] != version:
            st.markdown('<div class="siq-result siq-muted"><h2>Ready for analysis</h2><p>Your predicted sentiment and class probabilities will appear here.</p></div>', unsafe_allow_html=True)
            st.caption("The model predicts two classes: Positive and Negative. It does not have a separate neutral class.")
        else:
            _, _, label, neg, pos = result
            sentiment = "Positive" if label == 1 else "Negative"
            style = "siq-positive" if label == 1 else "siq-negative"
            probability = pos if label == 1 else neg
            st.markdown(f'<div class="siq-result {style}"><h2>{sentiment} sentiment</h2><p>Predicted class probability: {probability:.1%}</p></div>', unsafe_allow_html=True)
            st.write(f"**Positive · {pos:.1%}**")
            st.progress(float(np.clip(pos, 0, 1)))
            st.write(f"**Negative · {neg:.1%}**")
            st.progress(float(np.clip(neg, 0, 1)))
            if abs(pos - neg) < 0.20:
                st.info("The classifier is relatively uncertain about this review.")
            st.caption("Probabilities are model estimates, not guarantees of correctness.")
            export = pd.DataFrame([{"review": review, "sentiment": sentiment, "positive_probability": pos, "negative_probability": neg}])
            st.download_button("Download result", export.to_csv(index=False).encode("utf-8"), "sentiment_result.csv", "text/csv", use_container_width=True)
    if model is not None and result and result[0] == review and result[1] == version:
        with st.expander("Why did the model make this prediction?"):
            render_explanation(model, review)
    st.divider()
    st.markdown("**How it works**")
    steps = st.columns(3)
    for column, title, description in zip(steps, ["Text preparation", "Feature extraction", "Sentiment prediction"], ["Clean the review using the training script's preprocessing.", "Transform the text into TF-IDF unigram and bigram features.", "Use logistic regression to estimate positive and negative sentiment."]):
        column.markdown(f"**{title}**")
        column.caption(description)


def render_bulk(model, version):
    st.subheader("Bulk sentiment analysis")
    st.caption(f"Upload a CSV with an English review column. Up to {MAX_BATCH_ROWS:,} rows per file.")
    example_csv = pd.DataFrame({"review": list(EXAMPLES.values())}).to_csv(index=False)
    st.download_button("Download example CSV", example_csv.encode("utf-8"), "sample_reviews.csv", "text/csv")
    uploaded = st.file_uploader("Upload reviews", type=["csv"])
    if uploaded is None:
        st.info("Choose a CSV file to see its preview and select a text column.")
        return
    try:
        raw = uploaded.getvalue()
        if len(raw) > 20 * 1024 * 1024:
            st.error("The file exceeds 20 MB. Please upload a smaller CSV.")
            return
        from io import BytesIO
        frame = pd.read_csv(BytesIO(raw), nrows=MAX_BATCH_ROWS + 1)
    except Exception as exc:
        st.error(f"Unable to read CSV: {exc}")
        return
    if len(frame) > MAX_BATCH_ROWS:
        st.error(f"Please split your file into batches of {MAX_BATCH_ROWS:,} rows or fewer.")
        return
    if frame.empty or len(frame.columns) == 0:
        st.warning("This CSV contains no review rows.")
        return
    preferred = next((i for i, name in enumerate(frame.columns) if str(name).lower() in ["review", "text", "comment", "feedback", "sentence"]), 0)
    selected = st.selectbox("Column containing reviews", list(frame.columns), index=preferred)
    st.dataframe(frame.head(8), hide_index=True, use_container_width=True)
    signature = (hashlib.sha256(raw).hexdigest(), selected, version)
    if st.button("Analyze all reviews", type="primary", disabled=model is None):
        st.session_state.pop("bulk_prediction", None)
        try:
            with st.spinner("Analyzing reviews..."):
                result = frame.copy()
                values = result[selected].fillna("").astype(str)
                valid = values.map(lambda x: bool(clean_text(x)) and len(x) <= MAX_TEXT_LENGTH)
                # Avoid overwriting columns supplied by the user.
                def unique_name(base):
                    name, suffix = base, 2
                    while name in result.columns:
                        name = f"{base}_{suffix}"
                        suffix += 1
                    return name
                label_col = unique_name("predicted_sentiment")
                result[label_col] = "Skipped"
                pos_col = unique_name("positive_probability")
                result[pos_col] = np.nan
                neg_col = unique_name("negative_probability")
                result[neg_col] = np.nan
                if valid.any():
                    labels, neg, pos = predict_texts(model, values[valid].tolist())
                    result.loc[valid, label_col] = np.where(labels == 1, "Positive", "Negative")
                    result.loc[valid, pos_col] = pos
                    result.loc[valid, neg_col] = neg
                st.session_state["bulk_prediction"] = (signature, result, label_col)
        except Exception as exc:
            st.error(f"Bulk prediction failed: {exc}")
    saved = st.session_state.get("bulk_prediction")
    if model is None or not saved or saved[0] != signature:
        return
    _, result, label_col = saved
    counts = result[label_col].value_counts().reindex(["Positive", "Negative", "Skipped"], fill_value=0)
    total, positive, negative, skipped = st.columns(4)
    total.metric("Total reviews", f"{len(result):,}")
    positive.metric("Positive", f"{counts['Positive']:,}")
    negative.metric("Negative", f"{counts['Negative']:,}")
    skipped.metric("Skipped", f"{counts['Skipped']:,}")
    if counts["Skipped"]:
        st.caption(f"Blank, non-English-character-only, or over {MAX_TEXT_LENGTH:,}-character entries were skipped.")
    st.markdown("**Sentiment distribution**")
    st.bar_chart(counts.rename("Reviews"))
    st.dataframe(result, hide_index=True, use_container_width=True)
    st.download_button("Download analyzed CSV", result.to_csv(index=False).encode("utf-8-sig"), "sentiment_analysis.csv", "text/csv", type="primary")


def render_insights(metrics, metrics_error):
    st.subheader("Model performance")
    st.caption("Evaluation results read directly from the model's saved metrics.json file.")
    if metrics_error:
        st.warning("Evaluation metrics are unavailable. Predictions may still work.")
        with st.expander("Details"):
            st.code(metrics_error)
        return
    performance_cards(metrics)
    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Evaluation dataset**")
        train, test = st.columns(2)
        train.metric("Training samples", sample_count(metrics.get("train_samples")))
        test.metric("Test samples", sample_count(metrics.get("test_samples")))
        st.write("IMDB English movie reviews")
        st.caption("Precision, recall and F1 above refer to the positive class as calculated by train_model.py.")
    with right:
        st.markdown("**Confusion matrix**")
        try:
            matrix = np.asarray(metrics["confusion_matrix"])
            if matrix.shape != (2, 2):
                raise ValueError("Invalid matrix shape")
            cm = pd.DataFrame(matrix, index=["Actual negative", "Actual positive"], columns=["Predicted negative", "Predicted positive"])
            st.dataframe(cm, use_container_width=True)
            st.caption("Diagonal cells represent correct predictions.")
        except (KeyError, ValueError, TypeError):
            st.info("Confusion matrix not available.")
    report = metrics.get("classification_report")
    if isinstance(report, dict):
        rows = {name: values for name, values in report.items() if isinstance(values, dict)}
        if rows:
            st.markdown("**Classification report**")
            st.dataframe(pd.DataFrame.from_dict(rows, orient="index").round(4), use_container_width=True)
    st.download_button("Download evaluation report", json.dumps(metrics, indent=2), "metrics.json", "application/json")


def render_about():
    st.subheader("About the project")
    st.write("SentimentIQ AI is a portfolio project demonstrating a machine learning workflow, from natural-language preprocessing to model evaluation and interactive deployment.")
    st.markdown("**Technology stack**")
    st.write("Python · Streamlit · scikit-learn · pandas · NumPy · joblib")
    st.markdown("**Model**")
    st.write("TF-IDF vectorizer with unigram and bigram features, followed by logistic regression, trained on English IMDB movie reviews.")
    st.markdown("**Limitations**")
    st.write("The model is binary and may misinterpret sarcasm, mixed opinions, other languages or reviews from different industries. Model probabilities are not calibrated guarantees.")
    st.markdown("**Developed by Yash Rakhunde**")
    st.markdown("[View the GitHub repository](https://github.com/Yash-0330/Sentiment-Analysis-System-using-NLP)")


# Main dashboard: always executes on every Streamlit rerun.
model, version, model_error = get_model()
metrics, metrics_error = get_metrics()

with st.sidebar:
    st.markdown("## SentimentIQ AI")
    st.caption("NLP sentiment analytics")
    st.divider()
    page = st.radio("Workspace", ["Analyze review", "Bulk analysis", "Model insights", "About"], label_visibility="visible")
    st.divider()
    if model is None:
        st.warning("Model not available")
    else:
        st.success("Model ready")
    st.caption("TF-IDF + Logistic Regression")
    st.caption("English · Positive / Negative")
    st.divider()
    st.markdown("**Yash Rakhunde**")
    st.markdown("[GitHub repository](https://github.com/Yash-0330/Sentiment-Analysis-System-using-NLP)")

st.markdown('''<div class="siq-hero"><div class="eyebrow">SENTIMENTIQ AI</div><h1>Review intelligence</h1><p>Understand English reviews using natural language processing and machine learning.</p></div>''', unsafe_allow_html=True)

if model_error:
    setup_notice(model_error)
if page == "Analyze review":
    render_analyzer(model, version, metrics)
elif page == "Bulk analysis":
    render_bulk(model, version)
elif page == "Model insights":
    render_insights(metrics, metrics_error)
else:
    render_about()

st.caption("SentimentIQ AI · Machine learning portfolio project · Built by Yash Rakhunde")
