"""SentimentIQ: Streamlit application for IMDB review sentiment classification."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
st.set_page_config(page_title="SentimentIQ | NLP Intelligence", page_icon="💬", layout="wide")
st.markdown("""<style>
.stApp{background:#0b1020;color:#e2e8f0}
[data-testid="stSidebar"]{background:#111a2e}
[data-testid="stMetric"]{background:#172238;border:1px solid #304364;border-radius:14px;padding:17px}
.block-container{max-width:1350px;padding-top:2rem}
.hero{background:linear-gradient(115deg,#202e56,#193c44);border:1px solid #3d5571;border-radius:19px;padding:26px;margin-bottom:22px}
.hero h1{color:white!important;margin:0;font-size:2.7rem}
.hero p{color:#bcd4e5;margin:8px 0 0}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_model():
    path = MODEL_DIR / "sentiment_pipeline.joblib"
    return joblib.load(path) if path.exists() else None

@st.cache_data
def load_metrics():
    path = MODEL_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

try:
    model = load_model()
except Exception as error:
    model = None
    st.error(f"Unable to load model: {error}")
metrics = load_metrics()

st.sidebar.title("💠 SentimentIQ")
st.sidebar.caption("Text Analytics · Machine Learning · NLP")
page = st.sidebar.radio("Navigation",["🔎 Analyze review","📊 Batch analysis","📈 Model insights","ℹ️ About"])
st.sidebar.divider()
st.sidebar.write("**Model:** TF-IDF + Logistic Regression")
st.sidebar.write("**Dataset:** IMDB movie reviews")
st.sidebar.write("**Developer:** Yash Rakhunde")
st.sidebar.link_button("GitHub repository","https://github.com/Yash-0330/Sentiment-Analysis-System-using-NLP",use_container_width=True)

st.markdown('<div class="hero"><h1>💬 SentimentIQ</h1><p>AI-powered movie review intelligence — explore sentiment with natural language processing.</p></div>',unsafe_allow_html=True)
if model is None:
    st.warning("Prediction model not yet available. Train it locally using python train_model.py and add models/sentiment_pipeline.joblib to the repository. The interface is shown in preview mode.")

if page=="🔎 Analyze review":
    st.subheader("Analyze a review")
    st.caption("Enter an English movie review to classify it as Positive or Negative.")
    examples={
        "Positive example":"A fantastic movie with excellent acting and a wonderful story. I loved it.",
        "Negative example":"Very disappointing film, poor acting, slow pacing and an awful ending.",
        "Mixed example":"Great performances, but the plot was boring and I disliked the ending."
    }
    choice=st.selectbox("Sample input",["Custom review"]+list(examples))
    review=st.text_area("Your review",value=examples.get(choice,""),height=160,max_chars=10000,placeholder="Paste an English movie review...")
    a,b,c=st.columns(3)
    a.metric("Words",len(review.split()))
    b.metric("Characters",len(review))
    c.metric("Model status","Ready" if model is not None else "Not trained")
    if st.button("✨ Analyze sentiment",type="primary",disabled=model is None):
        if not review.strip():
            st.error("Please enter a review.")
        else:
            prediction=int(model.predict([review])[0])
            probabilities=model.predict_proba([review])[0]
            classes=list(model.named_steps["classifier"].classes_)
            negative=float(probabilities[classes.index(0)])
            positive=float(probabilities[classes.index(1)])
            score=positive if prediction==1 else negative
            if prediction==1:
                st.success("😊 Positive sentiment")
            else:
                st.error("😞 Negative sentiment")
            st.metric("Model probability for predicted class",f"{score:.1%}")
            frame=pd.DataFrame({"Sentiment":["Negative","Positive"],"Probability":[negative,positive]})
            chart=px.bar(frame,x="Sentiment",y="Probability",color="Sentiment",text=frame["Probability"].map(lambda v:f"{v:.1%}"),color_discrete_map={"Negative":"#f87171","Positive":"#34d399"})
            chart.update_layout(template="plotly_dark",showlegend=False,yaxis_range=[0,1],paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(chart,use_container_width=True)
            st.caption("Probabilities are model outputs, not independently calibrated confidence guarantees. The model has no neutral class.")

elif page=="📊 Batch analysis":
    st.subheader("Batch sentiment analysis")
    st.caption("Upload a CSV with a review-text column, analyze up to 2,000 reviews, and download the results.")
    file=st.file_uploader("Upload CSV",type=["csv"])
    if file:
        try:
            df=pd.read_csv(file)
            if df.empty:
                st.warning("The CSV is empty.")
            else:
                column=st.selectbox("Text column",df.columns.tolist())
                st.dataframe(df.head(),hide_index=True,use_container_width=True)
                if st.button("Analyze uploaded reviews",type="primary",disabled=model is None):
                    out=df.head(2000).copy()
                    texts=out[column].fillna("").astype(str)
                    valid=texts.str.strip().ne("")
                    out["sentiment"]="No text"
                    out["predicted_probability"]=np.nan
                    if valid.any():
                        predictions=model.predict(texts[valid].tolist())
                        probabilities=model.predict_proba(texts[valid].tolist()).max(axis=1)
                        out.loc[valid,"sentiment"]=["Positive" if int(p)==1 else "Negative" for p in predictions]
                        out.loc[valid,"predicted_probability"]=probabilities
                    st.session_state["sentiment_results"]=out
                if "sentiment_results" in st.session_state:
                    result=st.session_state["sentiment_results"]
                    counts=result["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
                    fig=px.pie(counts,names="Sentiment",values="Reviews",hole=.54,color="Sentiment",color_discrete_map={"Positive":"#34d399","Negative":"#f87171","No text":"#94a3b8"})
                    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig,use_container_width=True)
                    st.dataframe(result,use_container_width=True,hide_index=True)
                    st.download_button("Download analyzed CSV",result.to_csv(index=False).encode(),file_name="sentiment_results.csv",mime="text/csv")
        except Exception as error:
            st.error(f"Unable to read or analyze the CSV: {error}")

elif page=="📈 Model insights":
    st.subheader("Model evaluation and explainability")
    if metrics:
        a,b,c,d=st.columns(4)
        a.metric("Test accuracy",f"{metrics['accuracy']:.1%}")
        b.metric("Test F1 score",f"{metrics['f1']:.3f}")
        c.metric("Train reviews",f"{metrics['training_rows']:,}")
        d.metric("Test reviews",f"{metrics['test_rows']:,}")
        frame=pd.DataFrame(metrics["confusion_matrix"],index=["True negative","True positive"],columns=["Pred negative","Pred positive"])
        st.dataframe(frame,use_container_width=True)
        st.caption("Scores are from the corrected held-out IMDB test sample.")
    else:
        st.info("Run python train_model.py to generate real test-set metrics. No score is invented.")
    if model is not None:
        try:
            words=np.array(model.named_steps["tfidf"].get_feature_names_out())
            weights=model.named_steps["classifier"].coef_[0]
            good=pd.DataFrame({"Term":words[np.argsort(weights)[-12:]],"Weight":np.sort(weights)[-12:]})
            bad=pd.DataFrame({"Term":words[np.argsort(weights)[:12]],"Weight":np.sort(weights)[:12]})
            left,right=st.columns(2)
            with left:
                st.markdown("**Strongest positive features**")
                st.bar_chart(good.set_index("Term"))
            with right:
                st.markdown("**Strongest negative features**")
                st.bar_chart(bad.set_index("Term"))
        except Exception as error:
            st.info(f"Feature contribution chart unavailable: {error}")

else:
    st.subheader("About SentimentIQ")
    st.markdown("""
**SentimentIQ** is an educational NLP and machine-learning project for classifying English IMDB movie reviews.

**Workflow:** Text cleaning → TF-IDF features → Logistic Regression → Positive/Negative prediction.

**Model training:** The corrected training script fits the TF-IDF vectorizer **only on the training set** and uses the same fitted vectorizer for test reviews. This repairs an evaluation mistake in the original notebook.

**Limitations:** Binary only; neutral or mixed reviews must still be classified as positive or negative. Domain changes, sarcasm and languages other than English can reduce performance.
""")
st.divider()
st.caption("SentimentIQ © 2026 · Built by Yash Rakhunde · Portfolio and educational use")
