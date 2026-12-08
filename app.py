import streamlit as st
import pandas as pd
import joblib
import re
import os
import html
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from nltk.sentiment.vader import SentimentIntensityAnalyzer, VaderConstants
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="CS2 Review Radar", page_icon="🎯", layout="centered")
FOLDER = os.path.dirname(os.path.abspath(__file__))
SUBMISSIONS = os.path.join(FOLDER, "data", "user_reviews.csv")

# ---------------- same cleaning as the notebook ----------------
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


# VADER that reads its dictionary from our own file (data/vader_lexicon.txt),
# so it works on any computer without NLTK downloads
class Vader(SentimentIntensityAnalyzer):
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.lexicon_file = f.read()
        self.lexicon = self.make_lex_dict()
        self.constants = VaderConstants()


# ---------------- load models once (cached, so they are not reloaded on every click) ----------------
@st.cache_resource
def load_models():
    model = joblib.load(os.path.join(FOLDER, "model.pkl"))              # Logistic Regression
    tfidf = joblib.load(os.path.join(FOLDER, "vectorizer.pkl"))         # TF-IDF
    lda = joblib.load(os.path.join(FOLDER, "lda.pkl"))                  # LDA topic model
    lda_cv = joblib.load(os.path.join(FOLDER, "lda_vectorizer.pkl"))    # LDA word counts
    vader = Vader(os.path.join(FOLDER, "data", "vader_lexicon.txt"))   # VADER sentiment dictionary
    vader.lexicon.update({"cheater": -2.0, "cheaters": -2.0, "hacker": -2.0, "hackers": -2.0,
                          "lagging": -1.5, "laggy": -1.5, "crashing": -2.0, "crashes": -2.0,
                          "buggy": -1.5, "unplayable": -2.5, "uninstall": -1.5, "uninstalled": -1.5,
                          "toxic": -2.0, "trash": -2.0, "garbage": -2.0, "refund": -1.0, "goat": 2.0})
    return model, tfidf, lda, lda_cv, vader


model, tfidf, lda, lda_cv, vader = load_models()

# ---------------- topics ----------------
topic_words = lda_cv.get_feature_names_out()
topics = [[topic_words[j] for j in t.argsort()[::-1][:8]] for t in lda.components_]
# names chosen by reading each topic's top words in notebook Step 8
TOPIC_NAMES = ["Fun vs cheaters & toxic players", "Anti-cheat complaints",
               "Bans, Prime & competitive", "General opinions & community"]
# stems are not real words, so show readable versions
READABLE = {"competit": "competitive", "peopl": "people", "valv": "valve", "recommend": "recommend",
            "realli": "really", "doe": "does", "everi": "every", "abus": "abuse", "commun": "community"}
extra_words = ["game", "play", "not", "no", "just", "like", "good", "realli", "make", "time", "get", "im",
               "dont", "don", "cs", "counter", "strike", "valv", "ve", "ur", "tri", "want"]


def readable(word):
    if word in {"shit", "fuck", "bullshit", "dogshit"}:
        return word[0] + "*" * (len(word) - 1)              # hide swear words on screen
    return READABLE.get(word, word)


def find_topic(text):
    words = " ".join(w for w in clean_text(text).split() if w not in extra_words)
    vec = lda_cv.transform([words])
    matched = [topic_words[i] for i in vec.indices]          # words LDA knows from this review
    if len(matched) < 2:
        return None, matched                                  # 0 or 1 known word is not enough for a theme
    mix = lda.transform(vec)[0]                               # e.g. [0.80, 0.07, 0.07, 0.06]
    if mix.max() < 0.5:
        return None, matched                                  # no topic is clearly stronger than the others
    return int(mix.argmax()), matched


# ---------------- hybrid sentiment prediction ----------------
def predict(text):
    # VADER decides when the review has clear sentiment words, otherwise the ML model decides
    score = vader.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive", score, "VADER"
    if score <= -0.05:
        return "Negative", score, "VADER"
    vec = tfidf.transform([clean_text(text)])
    return model.predict(vec)[0], model.predict_proba(vec).max(), "ML model"


@st.cache_data
def topic_stats():
    # how many training reviews belong clearly to each topic, and how many of them are negative
    data = pd.read_csv(os.path.join(FOLDER, "data", "CS2_Reviews_1000.csv")).dropna(subset=["review"])
    counts = [[0, 0] for _ in topics]
    for review, label in zip(data["review"], data["sentiment"]):
        t, _ = find_topic(review)
        if t is not None:
            counts[t][0] += 1
            counts[t][1] += label == "Negative"
    return counts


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


st.markdown("""<style>
/* ---------- improvements ---------- */
.small {color:#a8a29e !important;}
.stButton > button:focus, .stButton > button:active, .stButton > button:focus-visible {
  background:#ff9a3c !important; color:#1a130c !important; border:none !important; outline:none !important;
  box-shadow:0 0 0 3px rgba(255,154,60,.35) !important;}
.stButton > button:disabled {opacity:.6;}
/* example buttons = secondary style (outlined) */
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"], [data-testid="baseButton-secondary"] {
  background:rgba(255,255,255,.04) !important; color:#d6d3d1 !important; border:1px solid rgba(255,255,255,.12) !important;
  font-weight:500 !important; font-size:.85rem !important; text-align:left; box-shadow:none !important;}
.stButton > button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover, [data-testid="baseButton-secondary"]:hover {
  border-color:#ff9a3c !important; color:#ff9a3c !important; transform:none;}
.stButton > button[kind="secondary"] p, [data-testid="stBaseButton-secondary"] p {font-weight:500 !important; font-size:.85rem !important;}
.rows {margin-top:.8rem; display:grid; grid-template-columns: 120px 1fr; gap:.35rem .8rem; font-size:.86rem;}
.rows .k {color:#a8a29e;} .rows .v {color:#e7e5e4;}
.rows .v b {color:#ff9a3c; font-weight:600;}
.warn {margin-top:.8rem; padding:.55rem .8rem; border-radius:10px; background:rgba(251,191,36,.08);
  border:1px solid rgba(251,191,36,.25); color:#fcd34d; font-size:.84rem;}
.topic-head {display:flex; justify-content:space-between; align-items:baseline; gap:1rem;}
.topic-head .tname {color:#f5f5f4; font-weight:600;}
.topic-head .tstat {color:#a8a29e; font-size:.8rem; white-space:nowrap;}
.negbar {height:5px; border-radius:99px; background:rgba(74,222,128,.35); margin:.5rem 0 .2rem; overflow:hidden;}
.negbar div {height:100%; background:#f87171;}
.summary {display:flex; gap:1rem; margin:.4rem 0 .6rem; font-size:.85rem; color:#a8a29e;}
.summary b {color:#f5f5f4;}
[data-testid="stDownloadButton"] button {background:transparent !important; color:#ff9a3c !important;
  border:1px solid rgba(255,154,60,.45) !important; border-radius:10px !important;}
[data-testid="stDownloadButton"] button:hover {background:rgba(255,154,60,.1) !important;}
@media (max-width: 700px) {
  .block-container {padding: 1.5rem 1.2rem 2rem !important; margin: 1rem .5rem !important;}
  .title {font-size: 2.2rem !important;}
  .rows {grid-template-columns: 1fr;}
}
</style>""", unsafe_allow_html=True)


def show_result(text):
    label, conf, method = predict(text)
    kind = "pos" if label == "Positive" else "neg"
    if method == "VADER":
        strength, how = abs(conf), f"VADER sentiment dictionary · score <b>{conf:+.2f}</b> (−1 to +1)"
    else:
        strength, how = conf, f"ML model (Logistic Regression) · confidence <b>{conf * 100:.1f}%</b>"
    t, matched = find_topic(text)
    if t is None:
        topic = "No clear topic" + (f" (only matched: {', '.join(map(readable, matched))})" if matched else "")
    else:
        topic = f"<b>{TOPIC_NAMES[t]}</b> (Topic {t + 1}) · matched: {', '.join(map(readable, matched))}"
    cleaned = clean_text(text)
    warning = ""
    if cleaned == "":
        warning = '<div class="warn">⚠ No English words found (only emoji, numbers or another language), so this result is a guess.</div>'
    st.markdown(f"""
    <div class="result {kind}">
      <div class="small">Sentiment</div>
      <div class="verdict">{label}</div>
      <div class="meter"><div style="width:{strength * 100:.0f}%"></div></div>
      <div class="rows">
        <span class="k">Decided by</span><span class="v">{how}</span>
        <span class="k">Cleaned text</span><span class="v">{html.escape(cleaned) or "—"}</span>
        <span class="k">Topic</span><span class="v">{topic}</span>
      </div>
      {warning}
    </div>""", unsafe_allow_html=True)


def section(num, name):
    st.markdown(f'<div class="section"><span class="num">{num}</span><span class="name">{name}</span></div>', unsafe_allow_html=True)


# ---------------- hero ----------------
st.markdown("""
<div class="hero">
  <div class="radar"></div>
  <div class="tag">COUNTER-STRIKE 2 · STEAM REVIEWS</div>
  <div class="title">Review Radar</div>
  <div class="sub">Find out how players feel about a review, and what it is about.</div>
</div>
""", unsafe_allow_html=True)

# ---------------- 1. analyse ----------------
section("01", "Analyse a review")
EXAMPLES = ["Too many cheaters, VAC does nothing", "Best game ever, love playing with friends",
            "The game keeps crashing and lagging", "Got banned, Prime is full of hackers"]
if "review" not in st.session_state:
    st.session_state.review = ""


def use_example(text):
    st.session_state.review = text


st.markdown('<div class="small" style="margin-bottom:.4rem">Try an example:</div>', unsafe_allow_html=True)
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    cols[i % 2].button(ex, key=f"ex{i}", on_click=use_example, args=(ex,), use_container_width=True)

review = st.text_area("Enter your review", key="review", placeholder="e.g. great maps but way too many cheaters...")
if st.button("Analyse", type="primary"):
    if review.strip() == "":
        st.warning("Please enter a review")
    else:
        show_result(review)

# ---------------- 2. submit ----------------
section("02", "Submit your review")
name = st.text_input("Name", placeholder="Your player name")
new_review = st.text_area("Your review", key="new", placeholder="Tell the community what you think...")
if st.button("Submit", type="primary"):
    if new_review.strip() == "":
        st.warning("Please enter a review")
    else:
        result, conf, method = predict(new_review)
        row = pd.DataFrame([[name.strip() or "anonymous", new_review.strip(), result]], columns=["name", "review", "sentiment"])
        row.to_csv(SUBMISSIONS, mode="a", header=not os.path.exists(SUBMISSIONS), index=False)
        st.success(f"Thanks! Your review was saved and predicted as {result}.")

if os.path.exists(SUBMISSIONS):
    saved = pd.read_csv(SUBMISSIONS)
    pos = (saved["sentiment"] == "Positive").sum()
    st.markdown(f'<div class="summary"><span><b>{len(saved)}</b> submitted</span><span><b style="color:#4ade80">{pos}</b> positive</span>'
                f'<span><b style="color:#f87171">{len(saved) - pos}</b> negative</span>'
                f'<span>{"showing latest 5" if len(saved) > 5 else ""}</span></div>', unsafe_allow_html=True)
    for _, r in saved.iloc[::-1].head(5).iterrows():
        st.markdown(f"""<div class="feed"><div><div class="who">{html.escape(str(r['name']))}</div>
        <div class="txt">{html.escape(str(r['review']))}</div></div><span class="chip {r['sentiment']}">{r['sentiment']}</span></div>""",
                    unsafe_allow_html=True)

# ---------------- 3. upload ----------------
section("03", "Upload a reviews file")
sample = pd.DataFrame({"review": ["best game ever love it", "too many cheaters in every match",
                                  "great maps and fun with friends", "worst update ever"]})
st.download_button("Download a sample CSV", sample.to_csv(index=False), "sample_reviews.csv", "text/csv")
file = st.file_uploader("Upload a CSV with a 'review' column", type="csv")
if file is not None:
    up = pd.read_csv(file)
    if "review" not in up.columns:
        st.error("The CSV must have a column called 'review'")
    else:
        up = up.dropna(subset=["review"])
        results = [predict(str(r)) for r in up["review"]]
        # reviews with no English words cannot be judged, so mark them "Unclear" instead of guessing
        up["sentiment"] = [("Unclear" if clean_text(r) == "" and res[2] == "ML model" else res[0])
                           for r, res in zip(up["review"], results)]
        up["decided_by"] = [("-" if s == "Unclear" else res[2]) for s, res in zip(up["sentiment"], results)]
        up["topic"] = [("-" if t is None else TOPIC_NAMES[t]) for t, _ in (find_topic(str(r)) for r in up["review"])]
        p = (up["sentiment"] == "Positive").sum()
        n = (up["sentiment"] == "Negative").sum()
        u = (up["sentiment"] == "Unclear").sum()
        st.markdown(f"""
        <div class="bar-row"><span style="width:70px">Positive</span>
          <div class="bar"><div style="width:{p / max(len(up), 1) * 100:.0f}%;background:#4ade80"></div></div><span>{p}</span></div>
        <div class="bar-row"><span style="width:70px">Negative</span>
          <div class="bar"><div style="width:{n / max(len(up), 1) * 100:.0f}%;background:#f87171"></div></div><span>{n}</span></div>
        <div class="bar-row"><span style="width:70px">Unclear</span>
          <div class="bar"><div style="width:{u / max(len(up), 1) * 100:.0f}%;background:#a8a29e"></div></div><span>{u}</span></div>
        """, unsafe_allow_html=True)
        st.dataframe(up, use_container_width=True, hide_index=True)
        st.download_button("Download results", up.to_csv(index=False), "review_results.csv", "text/csv")

# ---------------- 4. topics ----------------
section("04", "Topics in the reviews")
st.markdown('<div class="small" style="margin-bottom:.6rem">Found automatically with LDA topic modelling (unsupervised: it never sees the '
            'Positive/Negative labels). Bar = share of negative reviews in that topic.</div>', unsafe_allow_html=True)
stats = topic_stats()
for i, words in enumerate(topics):
    total, neg = stats[i]
    neg_pct = neg / total * 100 if total else 0
    chips = "".join(f'<span class="word">{readable(w)}</span>' for w in words)
    st.markdown(f"""<div class="feed" style="display:block">
      <div class="topic-head"><span class="tname">Topic {i + 1}: {TOPIC_NAMES[i]}</span>
      <span class="tstat">{total} reviews · {neg_pct:.0f}% negative</span></div>
      <div class="negbar"><div style="width:{neg_pct:.0f}%"></div></div>
      <div>{chips}</div></div>""", unsafe_allow_html=True)
