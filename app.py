import streamlit as st
import pandas as pd
import joblib
import re
import os
import html
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="CS2 Review Radar", page_icon="🎯", layout="centered")

# ---------------- model + same cleaning as the notebook ----------------
model = joblib.load("model.pkl")
tfidf = joblib.load("vectorizer.pkl")

stop_words = set(ENGLISH_STOP_WORDS)
stop_words.discard("not")
stop_words.discard("no")
ps = PorterStemmer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub("[^a-z ]", " ", text)
    tokens = wordpunct_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [ps.stem(w) for w in tokens]
    return " ".join(tokens)


# LDA topic model (saved by Step 8 of the notebook)
lda = joblib.load("lda.pkl")
lda_cv = joblib.load("lda_vectorizer.pkl")
topic_words = lda_cv.get_feature_names_out()
topics = [[topic_words[j] for j in t.argsort()[::-1][:6]] for t in lda.components_]
extra_words = ["game", "play", "not", "no", "just", "like", "good", "realli", "make", "time", "get", "im",
               "dont", "don", "cs", "counter", "strike", "valv", "ve", "ur", "tri", "want"]


def find_topic(text):
    words = " ".join(w for w in clean_text(text).split() if w not in extra_words)
    vec = lda_cv.transform([words])
    if vec.sum() == 0:
        return None                     # no known topic words in this review
    return lda.transform(vec).argmax()


def predict(text):
    vec = tfidf.transform([clean_text(text)])
    return model.predict(vec)[0], model.predict_proba(vec).max()



# ---------------- design (CSS) ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

#MainMenu, header, footer {visibility: hidden;}
html, body, p, label, div, textarea, input {font-family: 'Inter', sans-serif;}

/* background: dark with a soft desert glow */
.stApp {background:
  radial-gradient(ellipse at 50% -20%, rgba(74,222,128,.14), transparent 60%),
  radial-gradient(ellipse at 100% 100%, rgba(34,120,80,.12), transparent 50%),
  linear-gradient(180deg, #0e1a14 0%, #0a120e 45%, #070a09 100%);}
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main, [data-testid="stHeader"] {background: transparent !important;}

/* glass panel */
.block-container {max-width: 820px; margin: 2.5rem auto; padding: 2.5rem 3rem 3rem !important;
  background: rgba(16,16,18,.82); border: 1px solid rgba(255,255,255,.08); border-radius: 24px;
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
  box-shadow: 0 24px 60px rgba(0,0,0,.45);}

/* hero */
.hero {text-align:center; margin-bottom: 1.5rem;}
.radar {width:96px; height:96px; margin:0 auto 18px; border-radius:50%; position:relative;
  border:1.5px solid rgba(255,154,60,.6);
  background:
    radial-gradient(circle, transparent 48%, rgba(255,154,60,.25) 49%, transparent 51%),
    linear-gradient(rgba(255,154,60,.25),rgba(255,154,60,.25)) center/1px 100% no-repeat,
    linear-gradient(rgba(255,154,60,.25),rgba(255,154,60,.25)) center/100% 1px no-repeat;}
.radar::before {content:""; position:absolute; inset:0; border-radius:50%;
  background: conic-gradient(from 0deg, rgba(255,154,60,.45), transparent 70deg); animation: sweep 4s linear infinite;}
@keyframes sweep {to {transform: rotate(360deg);}}
.tag {color:#ff9a3c; font-size:.75rem; letter-spacing:.3em; font-weight:600;}
.title {font-family:'Rajdhani', 'Segoe UI', sans-serif; font-weight:700; font-size:3rem; color:#f5f5f4; letter-spacing:.02em; margin:.2rem 0;}
.sub {color:#a8a29e; font-size:1rem;}

/* section titles */
.section {display:flex; align-items:baseline; gap:12px; margin: 2.6rem 0 .9rem; padding-bottom:.6rem;
  border-bottom:1px solid rgba(255,255,255,.08);}
.section .num {font-family:'Rajdhani', 'Segoe UI', sans-serif; font-weight:700; color:#ff9a3c; font-size:1rem;}
.section .name {font-family:'Rajdhani', 'Segoe UI', sans-serif; font-weight:700; font-size:1.5rem; color:#f5f5f4;}

/* labels, inputs */
[data-testid="stWidgetLabel"] p, label p {color:#a8a29e !important; font-size:.85rem !important;}
[data-baseweb="textarea"], [data-baseweb="input"], [data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"] {
  background: rgba(0,0,0,.35) !important; border: 1px solid rgba(255,255,255,.12) !important; border-radius: 12px !important;}
[data-baseweb="textarea"] *, [data-baseweb="input"] *, [data-baseweb="base-input"], [data-testid="stTextAreaRootElement"] *, [data-testid="stTextInputRootElement"] * {
  background: transparent !important; color:#f5f5f4 !important;}
textarea::placeholder, input::placeholder {color: rgba(245,245,244,.35) !important;}
[data-baseweb="textarea"]:focus-within, [data-baseweb="input"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within {border-color:#ff9a3c !important;}

/* buttons */
.stButton > button {background:#ff9a3c; color:#1a130c; border:none; border-radius:10px; padding:.6rem 1.6rem;
  font-weight:600; transition: all .2s;}
.stButton > button:hover {background:#ffb066; color:#1a130c; transform: translateY(-1px); box-shadow:0 8px 20px rgba(255,154,60,.3);}
.stButton > button p {font-weight:600;}
[data-testid="stFileUploader"] section {background: rgba(0,0,0,.3); border:1px dashed rgba(255,255,255,.18); border-radius:12px;}

/* result card */
.result {margin-top:1.2rem; padding:1.3rem 1.5rem; border-radius:14px; background: rgba(0,0,0,.3);
  border:1px solid rgba(255,255,255,.08); animation: fade .35s ease-out;}
.result.pos {border-left:4px solid #4ade80;} .result.neg {border-left:4px solid #f87171;}
.result .verdict {font-family:'Rajdhani', 'Segoe UI', sans-serif; font-weight:700; font-size:1.9rem;}
.pos .verdict {color:#4ade80;} .neg .verdict {color:#f87171;}
.meter {height:6px; background:rgba(255,255,255,.08); border-radius:99px; margin:.6rem 0 .4rem; overflow:hidden;}
.meter div {height:100%; border-radius:99px;}
.pos .meter div {background:#4ade80;} .neg .meter div {background:#f87171;}
.small {color:#78716c; font-size:.82rem;}
@keyframes fade {from {opacity:0; transform:translateY(6px);} to {opacity:1; transform:none;}}

/* submitted reviews */
.feed {display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:.8rem 1rem; margin:.5rem 0;
  background: rgba(0,0,0,.25); border-radius:10px;}
.feed .who {color:#78716c; font-size:.78rem;}
.feed .txt {color:#e7e5e4;}
.chip {font-size:.72rem; font-weight:600; padding:.2rem .6rem; border-radius:99px; white-space:nowrap;}
.chip.Positive {color:#4ade80; background:rgba(74,222,128,.12);} .chip.Negative {color:#f87171; background:rgba(248,113,113,.12);}

.word {display:inline-block; margin:.3rem .35rem 0 0; padding:.2rem .65rem; border-radius:99px; font-size:.82rem; color:#e7e5e4; background:rgba(255,154,60,.12); border:1px solid rgba(255,154,60,.25);}
/* upload summary */
.bar-row {display:flex; align-items:center; gap:10px; margin:.5rem 0; font-size:.85rem; color:#a8a29e;}
.bar-row .bar {flex:1; height:10px; background:rgba(255,255,255,.08); border-radius:99px; overflow:hidden;}
.bar-row .bar div {height:100%; border-radius:99px;}
.footer {text-align:center; margin-top:3rem; color:#57534e; font-size:.78rem;}
</style>
""", unsafe_allow_html=True)

# very faint tactical map lines behind the panel (Counter-Strike feel, kept subtle)
from urllib.parse import quote
map_svg = """<svg viewBox="0 0 1600 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<g fill="none" stroke="rgba(110,231,160,.08)" stroke-width="3">
<rect x="70" y="60" width="260" height="190"/><rect x="1270" y="60" width="260" height="190"/>
<rect x="70" y="650" width="260" height="190"/><rect x="1270" y="650" width="260" height="190"/>
<path d="M200 250 V390 M200 510 V650"/><path d="M1400 250 V390 M1400 510 V650"/>
<path d="M330 155 H420"/><path d="M1180 155 H1270"/>
<path d="M330 745 H420"/><path d="M1180 745 H1270"/>
<rect x="130" y="390" width="140" height="120"/><rect x="1330" y="390" width="140" height="120"/></g>
<g font-family="monospace" font-size="24" fill="rgba(110,231,160,.13)" letter-spacing="4">
<text x="95" y="95">B SITE</text><text x="1295" y="95">A SITE</text>
<text x="95" y="685">T SPAWN</text><text x="1295" y="685">CT SPAWN</text>
<text x="160" y="458">MID</text><text x="1360" y="458">MID</text></g></svg>"""
st.markdown(f"""<style>.stApp::before {{content:""; position:fixed; inset:0; pointer-events:none;
background: url("data:image/svg+xml;utf8,{quote(map_svg)}") center/100% 100% no-repeat;}}</style>""", unsafe_allow_html=True)


def show_result(label, conf, text):
    kind = "pos" if label == "Positive" else "neg"
    t = find_topic(text)
    topic_label = "none found" if t is None else f"<b style='color:#ff9a3c'>Topic {t + 1}</b> ({', '.join(topics[t][:4])})"
    st.markdown(f"""
    <div class="result {kind}">
      <div class="small">Sentiment</div>
      <div class="verdict">{label}</div>
      <div class="meter"><div style="width:{conf*100:.0f}%"></div></div>
      <div class="small">Confidence {conf*100:.1f}% · cleaned text: {html.escape(clean_text(text)) or "-"}</div>
      <div class="small" style="margin-top:.5rem">Related topic: {topic_label}</div>
    </div>""", unsafe_allow_html=True)


def section(num, name):
    st.markdown(f'<div class="section"><span class="num">{num}</span><span class="name">{name}</span></div>', unsafe_allow_html=True)


# ---------------- hero ----------------
st.markdown(f"""
<div class="hero">
  <div class="radar"></div>
  <div class="tag">COUNTER-STRIKE 2 · STEAM REVIEWS</div>
  <div class="title">Review Radar</div>
  <div class="sub">Find out whether a player review is positive or negative.</div>
</div>
""", unsafe_allow_html=True)

# ---------------- 1. analyse ----------------
section("01", "Analyse a review")
review = st.text_area("Enter your review", placeholder="e.g. great maps but way too many cheaters...")
if st.button("Analyse"):
    if review.strip() == "":
        st.warning("Please enter a review")
    else:
        result, conf = predict(review)
        show_result(result, conf, review)

# ---------------- 2. submit ----------------
section("02", "Submit your review")
name = st.text_input("Name", placeholder="Your player name")
new_review = st.text_area("Your review", key="new", placeholder="Tell the community what you think...")
if st.button("Submit"):
    if new_review.strip() == "":
        st.warning("Please enter a review")
    else:
        result, conf = predict(new_review)
        row = pd.DataFrame([[name or "anonymous", new_review, result]], columns=["name", "review", "sentiment"])
        row.to_csv("data/user_reviews.csv", mode="a", header=not os.path.exists("data/user_reviews.csv"), index=False)
        st.success(f"Review saved! Sentiment: {result}")

if os.path.exists("data/user_reviews.csv"):
    saved = pd.read_csv("data/user_reviews.csv")
    st.markdown(f'<div class="small" style="margin-top:1.2rem">Submitted reviews ({len(saved)})</div>', unsafe_allow_html=True)
    for _, r in saved.iloc[::-1].iterrows():
        st.markdown(f"""<div class="feed"><div><div class="who">{html.escape(str(r['name']))}</div>
        <div class="txt">{html.escape(str(r['review']))}</div></div><span class="chip {r['sentiment']}">{r['sentiment']}</span></div>""",
                    unsafe_allow_html=True)

# ---------------- 3. upload ----------------
section("03", "Upload a reviews file")
file = st.file_uploader("Upload a CSV with a 'review' column", type="csv")
if file is not None:
    up = pd.read_csv(file)
    if "review" not in up.columns:
        st.error("The CSV must have a column called 'review'")
    else:
        up["sentiment"] = up["review"].apply(lambda x: predict(x)[0])
        p = (up["sentiment"] == "Positive").sum()
        n = (up["sentiment"] == "Negative").sum()
        st.markdown(f"""
        <div class="bar-row"><span style="width:70px">Positive</span>
          <div class="bar"><div style="width:{p/len(up)*100:.0f}%;background:#4ade80"></div></div><span>{p}</span></div>
        <div class="bar-row"><span style="width:70px">Negative</span>
          <div class="bar"><div style="width:{n/len(up)*100:.0f}%;background:#f87171"></div></div><span>{n}</span></div>
        """, unsafe_allow_html=True)
        st.dataframe(up)

# ---------------- 4. topics ----------------
section("04", "Topics in the reviews")
st.markdown('<div class="small" style="margin-bottom:.6rem">Found automatically with LDA topic modelling (unsupervised: it never sees the Positive/Negative labels).</div>',
            unsafe_allow_html=True)
for i, words in enumerate(topics):
    chips = "".join(f'<span class="word">{w}</span>' for w in words)
    st.markdown(f'<div class="feed"><div><div class="who">Topic {i + 1}</div><div>{chips}</div></div></div>', unsafe_allow_html=True)