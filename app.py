from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "spam.csv"

STOP_WORDS = set(ENGLISH_STOP_WORDS)


def preprocess_text(text):
    text = re.sub(r"[^a-z\s]", "", str(text).lower())
    return " ".join(
        word for word in text.split() if word not in STOP_WORDS
    )


@st.cache_resource
def load_model():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Add spam.csv to the project folder."
        )

    data = pd.read_csv(DATASET_PATH, encoding="latin1")
    required_columns = {"v1", "v2"}
    if not required_columns.issubset(data.columns):
        raise ValueError("spam.csv must contain the columns 'v1' and 'v2'.")

    messages = data["v2"].fillna("").map(preprocess_text)
    labels = data["v1"].map(lambda label: 1 if label == "spam" else 0)

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=3000)),
            ("classifier", LinearSVC()),
        ]
    )
    model.fit(messages, labels)
    return model


st.set_page_config(page_title="Message Guard", page_icon="✉️", layout="wide")
model = load_model()
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root { --ink: #17221d; --muted: #65736b; --paper: #f2efe7; --lime: #c9f36a; --coral: #ff765e; }
    .stApp { color: var(--ink); background-color: var(--paper); background-image: linear-gradient(135deg, rgba(201,243,106,.18), transparent 38%), repeating-linear-gradient(0deg, transparent, transparent 38px, rgba(23,34,29,.035) 39px); font-family: 'Space Grotesk', sans-serif; }
    .block-container { max-width: 1120px; padding-top: 6rem; padding-bottom: 3rem; }
    h1, h2, p, label { font-family: 'Space Grotesk', sans-serif; }
    .eyebrow { color: var(--muted); font: 500 11px 'DM Mono', monospace; }
    .hero-title { margin: 20px 0; color: var(--ink); font-size: clamp(52px, 7vw, 88px); line-height: .94; font-weight: 600; }
    .hero-title em { color: #708d39; font-style: normal; }
    .lede { max-width: 330px; color: var(--muted); font-size: 17px; line-height: 1.5; }
    .model-status { margin-top: 42px; color: var(--ink); font: 500 12px 'DM Mono', monospace; }
    .checker { padding: clamp(24px, 4vw, 46px); border: 1px solid #d6d5ca; background: #fbfaf6; box-shadow: 12px 12px 0 rgba(23,34,29,.09); }
    .checker-title { margin: 8px 0 24px; color: var(--ink); font-size: 32px; font-weight: 500; }
    div[data-testid="stTextArea"] textarea { min-height: 190px; border: 1px solid #d6d5ca; border-radius: 0; background: #f5f4ee; color: var(--ink); font: 16px/1.5 'Space Grotesk', sans-serif; }
    div[data-testid="stTextArea"] textarea:focus { border-color: var(--ink); box-shadow: 4px 4px 0 var(--lime); }
    div[data-testid="stButton"] button { min-height: 48px; border: 1px solid var(--ink); border-radius: 0; background: var(--lime); color: var(--ink); font-weight: 600; }
    div[data-testid="stButton"] button:hover { border-color: var(--ink); color: var(--ink); box-shadow: 4px 4px 0 var(--ink); }
    @media (max-width: 700px) { .block-container { padding-top: 2rem; } .model-status { margin: 12px 0 28px; } .hero-title { font-size: 56px; } }
    </style>
    """,
    unsafe_allow_html=True,
)

intro, checker = st.columns([0.85, 1.15], gap="large", vertical_alignment="center")
with intro:
    st.markdown('<p class="eyebrow">MESSAGE GUARD &nbsp; / &nbsp; TEXT CLASSIFIER</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Know what<br><em>arrived.</em></h1>', unsafe_allow_html=True)
    st.markdown('<p class="lede">Paste a message and let the trained model look for the signals of spam.</p>', unsafe_allow_html=True)
    st.markdown('<p class="model-status">● &nbsp; Model ready for a check</p>', unsafe_allow_html=True)

with checker:
    st.markdown('<div class="checker">', unsafe_allow_html=True)
    st.markdown('<p class="eyebrow">01 / INBOX SCAN</p><h2 class="checker-title">What did they say?</h2>', unsafe_allow_html=True)
    message = st.text_area(
        "Message content",
        placeholder="Paste an SMS, email, or notification here...",
        height=190,
        label_visibility="visible",
    )
    st.caption("Private by design · analyzed in this app")
    if st.button("Check message  ↗", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Enter a message to check.")
        else:
            prediction = model.predict([preprocess_text(message)])[0]
            if prediction == 1:
                st.error("Spam detected")
            else:
                st.success("Looks like ham")
    st.markdown('</div>', unsafe_allow_html=True)
