import json
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fake_news_pipeline.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

st.set_page_config(
    page_title="NewsLens | Fake News Detection",
    page_icon="📰",
    layout="wide",
)

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1050px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 16px;
       background: linear-gradient(120deg,#15233b,#263f66); color: white;}
.hero h1 {margin: 0; font-size: 2.25rem;}
.hero p {color: #dbe7f7; margin-bottom: 0;}
.small-note {color: #777; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>📰 NewsLens</h1>
  <p>Machine-learning based news text classification using TF-IDF and Logistic Regression</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

pipeline = load_pipeline()

with st.sidebar:
    st.header("About this project")
    st.write("A text-classification demo trained on a labelled CSV dataset.")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Text features:** TF-IDF (unigrams + bigrams)")
    st.divider()
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.subheader("Held-out test results")
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        st.caption(f"Test samples: {metrics.get('test_samples', '—')}")
        st.caption("These results are based on the small starter dataset, not a benchmark.")

if pipeline is None:
    st.warning("The trained model has not been created yet.")
    st.code("python -m pip install -r requirements.txt\npython model_training.py\nstreamlit run app.py", language="bash")
    st.stop()

st.subheader("Check a news headline or paragraph")
st.write("Paste the text you want the model to classify.")
news_text = st.text_area(
    "News text",
    height=170,
    placeholder="Example: The government announced a new policy today...",
    label_visibility="collapsed",
)

check = st.button("Analyse text", type="primary")

if check:
    if not news_text.strip():
        st.warning("Please enter a news headline or paragraph first.")
    elif len(news_text.strip()) < 20:
        st.warning("Please enter a little more text (at least 20 characters) for a more useful prediction.")
    else:
        prediction = pipeline.predict([news_text.strip()])[0]
        probabilities = pipeline.predict_proba([news_text.strip()])[0]
        classes = list(pipeline.classes_)
        confidence = float(probabilities[classes.index(prediction)])

        st.divider()
        left, right = st.columns([2, 1])
        with left:
            if prediction == "FAKE":
                st.error("Model prediction: LIKELY FAKE")
            else:
                st.success("Model prediction: LIKELY REAL")
            st.write(f"**Model confidence:** {confidence:.1%}")
            st.progress(confidence)
        with right:
            st.metric("Predicted label", prediction)
            st.metric("Confidence", f"{confidence:.1%}")

        if confidence < 0.60:
            st.warning("Low confidence: treat this result as uncertain and verify the claim independently.")
        st.info(
            "Important: This is an educational machine-learning classifier, not a fact-checking service. "
            "It learns patterns from the training examples and can be wrong. Check the original source, "
            "date, evidence and trusted fact-checkers before sharing a claim."
        )

st.divider()
st.caption("Academic/placement project • Python • Scikit-learn • Streamlit")
