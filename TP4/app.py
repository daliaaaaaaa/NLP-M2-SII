# app.py — Streamlit UI for your Naive Bayes lab
import os, re, pickle
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd
import nltk
from nltk.stem import SnowballStemmer, PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
import streamlit as st

# --------------------------
# Setup & Utilities
# --------------------------
@st.cache_resource
def _ensure_nltk():
    try:
        nltk.corpus.stopwords.words('english')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.corpus.wordnet.ensure_loaded()
    except Exception:
        try:
            nltk.download('wordnet')
        except Exception:
            pass
_ensure_nltk()
STOPWORDS = set(nltk.corpus.stopwords.words('english'))
TOKENIZER = RegexpTokenizer(r'(?:[A-Za-z]\.)+|[A-Za-z]+[-@]\d+(?:\.\d+)?|\d+[A-Za-z]+|\d+(?:[.,-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+')

DEFAULT_CLASS_NAMES = {
    1: "Metaheuristics",
    2: "Machine & Deep Learning",
    3: "Hybrid: Metaheuristics + ML/DL",
    4: "Others"
}

def build_normalizer(stem_mode: str):
    # stem_mode: 'Porter Stemmer' | 'Snowball Stemmer' | 'WordNet Lemma' | 'None'
    if stem_mode == "Porter Stemmer":
        stemmer = PorterStemmer()
        return lambda t: stemmer.stem(t)
    elif stem_mode == "Snowball Stemmer":
        stemmer = SnowballStemmer("english")
        return lambda t: stemmer.stem(t)
    elif stem_mode == "WordNet Lemma":
        lemm = WordNetLemmatizer()
        return lambda t: lemm.lemmatize(t)
    else:
        return lambda t: t

def preprocess_text(text: str, stem_mode: str = "Snowball Stemmer", normalize: bool = False) -> list:
    # Remove special tokens
    text = re.sub(r"</?s>", " ", text)
    tokens = TOKENIZER.tokenize(text)
    tokens = [t.lower() for t in tokens]
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    stemmer_fn = build_normalizer(stem_mode)
    tokens = [stemmer_fn(t) for t in tokens]
    if normalize:
        # Drop tokens with no letters (rudimentary)
        tokens = [t for t in tokens if re.search(r"[a-z]", t)]
    return tokens

def load_articles_and_labels(text_dir: str, label_dir: str, preprocess: bool = True,
                             stem_mode: str = "Snowball Stemmer", normalize: bool = False,
                             volume: int = None, scope: str = "one") -> pd.DataFrame:
    """
    scope options:
      - 'one': only articles whose filename contains Volume_<volume>
      - 'all': all articles found
    """
    data = []
    text_dir = Path(text_dir)
    label_dir = Path(label_dir)
    if not text_dir.exists() or not label_dir.exists():
        return pd.DataFrame()

    for filename in sorted(os.listdir(text_dir)):
        if filename.startswith('.'):
            continue
        if scope == "one" and volume is not None and (f"Volume_{volume}" not in filename):
            continue
        tpath = text_dir / filename
        lpath = label_dir / filename
        if not tpath.is_file() or not lpath.is_file():
            continue

        try:
            text = tpath.read_text(encoding="utf-8", errors="ignore").strip()
            label = int(lpath.read_text(encoding="utf-8", errors="ignore").strip())
            # Extract article id and volume from filename
            m = re.search(r"Article_(\d+)_Volume_(\d+)", filename)
            article_id = int(m.group(1)) if m else None
            volume_no = int(m.group(2)) if m else None

            entry = {
                "article_id": article_id,
                "volume": volume_no,
                "filename": filename,
                "text": text,
                "label": label
            }
            if preprocess:
                toks = preprocess_text(text, stem_mode=stem_mode, normalize=normalize)
                entry["tokens"] = toks
                entry["token_count"] = len(toks)

            data.append(entry)
        except Exception as e:
            # Keep going if a file is malformed
            st.warning(f"Skipped {filename}: {e}")
            continue

    df = pd.DataFrame(data)
    if not df.empty:
        df = df.sort_values(["volume", "article_id"], na_position="last").reset_index(drop=True)
    return df

def train_naive_bayes(df: pd.DataFrame, class_names: dict, alpha: float = 1.0):
    # Build vocabulary
    all_tokens = [w for toks in df["tokens"] for w in toks]
    vocab = set(all_tokens)
    vocab_size = len(vocab)

    # Priors
    N = len(df)
    class_doc_counts = df["label"].value_counts().to_dict()
    class_priors = {c: class_doc_counts[c] / N for c in sorted(class_doc_counts)}

    # Word counts per class
    word_counts_per_class = defaultdict(Counter)
    total_words_per_class = defaultdict(int)
    for _, row in df.iterrows():
        c = row["label"]
        for w in row["tokens"]:
            word_counts_per_class[c][w] += 1
            total_words_per_class[c] += 1

    # Conditional probabilities with Laplace smoothing
    word_probs_per_class = {}
    for c in sorted(class_doc_counts):
        denom = total_words_per_class[c] + alpha * vocab_size
        word_probs_per_class[c] = {w: (word_counts_per_class[c][w] + alpha) / denom for w in vocab}

    model = {
        "vocabulary": vocab,
        "vocab_size": vocab_size,
        "class_priors": class_priors,
        "word_probs_per_class": word_probs_per_class,
        "total_words_per_class": total_words_per_class,
        "class_names": class_names,
        "alpha": alpha,
    }
    return model, vocab

def predict_naive_bayes(tokens, model):
    class_priors = model["class_priors"]
    word_probs_per_class = model["word_probs_per_class"]
    total_words_per_class = model["total_words_per_class"]
    vocab_size = model["vocab_size"]
    alpha = model.get("alpha", 1.0)

    class_log_probs = {}
    for c in class_priors:
        lp = np.log(class_priors[c])
        denom_backoff = total_words_per_class[c] + alpha * vocab_size
        for w in tokens:
            lp += np.log(word_probs_per_class[c].get(w, (alpha / denom_backoff)))
        class_log_probs[c] = lp
    pred = max(class_log_probs, key=class_log_probs.get)
    return pred, class_log_probs

# --------------------------
# UI
# --------------------------
st.set_page_config(page_title="Naive Bayes Classifier — Lab", layout="wide")

st.markdown("### Part 5 \\ Text Classification")
st.markdown("#### Naive Bayes classifier")

# Left controls (scope + volume + normalization)
col_scope, col_vol, col_norm, spacer = st.columns([1.6, 1, 1, 3])
scope_choice = col_scope.radio("",
    options=["Content of one volume", "Content of all articles"],
    index=0, horizontal=True, label_visibility="collapsed")
scope = "one" if scope_choice.startswith("Content of one") else "all"

volume = col_vol.number_input("Volume n°:", min_value=1, step=1, value=18)
normalize_tokens = col_norm.checkbox("Normalization", value=False)

# Right controls (stemming/lemma + action buttons + test article)
right = st.columns([2, 1, 1, 1])
stem_mode = right[0].selectbox("Lemmatization and Stemming:", ["Porter Stemmer", "Snowball Stemmer", "WordNet Lemma", "None"], index=0)
btn_visual = right[1].button("Visualization", use_container_width=True)
btn_train  = right[2].button("Training", use_container_width=True)
btn_test   = right[3].button("Testing", use_container_width=True)

# Paths (let user input; default to your lab paths)
with st.expander("Data paths", expanded=True):
    c1, c2, c3 = st.columns([2,2,1.2])
    text_dir = c1.text_input("All-in-many (texts) folder", value=str(Path("..") / "All-in-many"))
    label_dir = c2.text_input("All-in-many_classification (labels) folder", value=str(Path("..") / "All-in-many_classification"))
    alpha = float(c3.number_input("Laplace smoothing α", min_value=0.01, max_value=10.0, step=0.01, value=1.0))
    top_words_display = int(c3.number_input("Top words displayed (Training)", min_value=5, max_value=100, step=5, value=20))

test_article_no = st.number_input("Test article n°:", min_value=1, step=1, value=1)

# --------------------------
# Load data (cached by parameters)
# --------------------------
@st.cache_data(show_spinner=False)
def _load_df(text_dir, label_dir, stem_mode, normalize, scope, volume):
    df = load_articles_and_labels(
        text_dir=text_dir,
        label_dir=label_dir,
        preprocess=True,
        stem_mode=stem_mode,
        normalize=normalize,
        volume=int(volume) if scope == "one" else None,
        scope=scope
    )
    return df

df = _load_df(text_dir, label_dir, stem_mode, normalize_tokens, scope, volume)

if df.empty:
    st.warning("No articles loaded. Check your folder paths and/or volume filter.")
    st.stop()

# Display basic stats header
st.caption(f"Loaded **{len(df)}** articles | Article IDs range: {df['article_id'].min()} to {df['article_id'].max()}")

# ========== Visualization ==========
if btn_visual:
    st.subheader("A. Visualization of the article numbers along with their labels.")
    df_display = df.copy()
    df_display["N° Article"] = df_display["article_id"]
    df_display["N° label"] = df_display["label"]
    df_display["Label"] = df_display["label"].map(DEFAULT_CLASS_NAMES)
    st.dataframe(df_display[["N° Article","N° label","Label"]], use_container_width=True, hide_index=True)

# ========== Training ==========
if btn_train:
    st.subheader("B. Learning (estimating) the probabilities P(c) and P(w|c)")
    model, vocab = train_naive_bayes(df, DEFAULT_CLASS_NAMES, alpha=alpha)

    # Class priors table
    st.markdown("##### Estimating the class probabilities P(c)")
    priors = model["class_priors"]
    priors_table = pd.DataFrame({
        "1st Class": [round(priors.get(1, 0.0), 4)],
        "2nd Class": [round(priors.get(2, 0.0), 4)],
        "3rd Class": [round(priors.get(3, 0.0), 4)],
        "4th Class": [round(priors.get(4, 0.0), 4)],
    })
    st.dataframe(priors_table, hide_index=True, use_container_width=True)

    # Conditional probabilities table — show top words by overall frequency
    st.markdown("##### Estimating the conditional probabilities P(w|c)")
    overall_counts = Counter()
    # Reconstruct raw counts approximately from probabilities; or compute anew from df tokens per class
    counts_per_class = defaultdict(Counter)
    for _, row in df.iterrows():
        counts_per_class[row["label"]].update(row["tokens"])
        overall_counts.update(row["tokens"])
    top_words = [w for w, _ in overall_counts.most_common(top_words_display)]

    rows = []
    for w in top_words:
        row = {"P(w|c)": w}
        for c in [1,2,3,4]:
            row[f"{c}st Class" if c==1 else f"{c}nd Class" if c==2 else f"{c}rd Class" if c==3 else f"{c}th Class"] = round(model["word_probs_per_class"].get(c, {}).get(w, 0.0), 6)
        rows.append(row)
    cond_df = pd.DataFrame(rows)
    st.dataframe(cond_df, use_container_width=True, hide_index=True)

    with st.expander("Download trained model"):
        b = pickle.dumps(model)
        st.download_button("Download model.pkl", data=b, file_name="nb_model.pkl")

    # Save to session for Testing
    st.session_state["nb_model"] = model

# ========== Testing ==========
if btn_test:
    if "nb_model" not in st.session_state:
        st.error("Train the model first.")
    else:
        model = st.session_state["nb_model"]
        # ordered by article
        df_sorted = df.sort_values(["volume","article_id"]).reset_index(drop=True)
        if 1 <= int(test_article_no) <= len(df_sorted):
            row = df_sorted.iloc[int(test_article_no)-1]
        else:
            st.error("Test article n° out of range.")
            st.stop()
        tokens = row["tokens"]
        pred, class_log_probs = predict_naive_bayes(tokens, model)

        st.markdown("##### Test result")
        left, right = st.columns([2,2])
        with left:
            st.write(f"**Article ID:** {row['article_id']} | **Filename:** {row['filename']}")
            st.write(f"**True Class:** {row['label']} ({DEFAULT_CLASS_NAMES.get(row['label'],'')})")
            st.write(f"**Predicted:** {pred} ({DEFAULT_CLASS_NAMES.get(pred,'')})")
            st.write(f"**Correct:** {'YES' if pred == row['label'] else 'NO'}")

        with right:
            prob_rows = []
            for c in sorted(class_log_probs):
                prob_rows.append({
                    "Class": f"{c} - {DEFAULT_CLASS_NAMES.get(c,'')}",
                    "Log P(c) × ∏ P(w|c)": round(float(class_log_probs[c]), 3)
                })
            st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)

        st.markdown("##### Detailed P(w|c) for first 5 tokens")
        word_prob_data = []
        for w in tokens[:]:
            r = {"Word": w}
            for c in [1,2,3,4]:
                r[f"c={c} [{DEFAULT_CLASS_NAMES.get(c,'')}]"] = f"{model['word_probs_per_class'].get(c, {}).get(w, 0.0):.6f}"
            word_prob_data.append(r)
        st.dataframe(pd.DataFrame(word_prob_data), use_container_width=True, hide_index=True)
