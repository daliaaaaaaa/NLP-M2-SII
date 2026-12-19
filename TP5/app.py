# app.py

import os
import re
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import nltk
from nltk.stem import PorterStemmer, SnowballStemmer

# ============================================================
# 0. NLTK SETUP
# ============================================================

try:
    nltk.corpus.stopwords.words('english')
except LookupError:
    nltk.download('stopwords')


# ============================================================
# 1. PREPROCESSING
# ============================================================

def preprocess_text(text: str,
                    stem_mode: str = "Porter Stemmer",
                    normalize: bool = False) -> list:
    """
    Preprocess text:
      - remove <s>, </s>
      - tokenize via regex
      - lowercase
      - remove stopwords
      - stemming (Porter or Snowball)
    """
    # Remove special tokens
    text = re.sub(r"</?s>", " ", text)

    # Tokenizer (same pattern you used)
    tokenizer = nltk.RegexpTokenizer(
        r'(?:[A-Za-z]\.)+|[A-Za-z]+[-@]\d+(?:\.\d+)?|\d+[A-ZaZ]+|\d+(?:[.,-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+'
    )
    tokens = tokenizer.tokenize(text)

    # Lowercase
    tokens = [t.lower() for t in tokens]

    # Remove stopwords
    stop = set(nltk.corpus.stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop and len(t) > 1]

    # Stemming
    if stem_mode == "Porter Stemmer":
        stemmer = PorterStemmer()
    elif stem_mode == "Snowball Stemmer":
        stemmer = SnowballStemmer("english")
    else:
        stemmer = PorterStemmer()

    tokens = [stemmer.stem(t) for t in tokens]

    # normalize flag unused in your code; kept for compatibility
    return tokens


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_articles_and_labels(text_dir: Path,
                             label_dir: Path,
                             preprocess: bool = True,
                             stem_mode: str = "Porter Stemmer",
                             normalize: bool = False,
                             volume: int = None,
                             scope: str = "one") -> pd.DataFrame:
    """
    Load training articles and labels.

    text_dir  : path to All-in-many
    label_dir : path to All-in-many_classification
    scope     : "one" -> only Volume_{volume}, "all" -> ignore volume filter
    """
    data = []

    if not text_dir.exists() or not label_dir.exists():
        st.error(f"Training directories not found: {text_dir} / {label_dir}")
        return pd.DataFrame()

    for filename in sorted(os.listdir(text_dir)):
        if filename.startswith('.'):
            continue

        # Filter by volume if requested
        if scope == "one" and volume is not None and f"Volume_{volume}" not in filename:
            continue

        tpath = text_dir / filename
        lpath = label_dir / filename

        if not tpath.is_file() or not lpath.is_file():
            continue

        try:
            text = tpath.read_text(encoding="utf-8", errors="ignore").strip()
            label = int(lpath.read_text(encoding="utf-8", errors="ignore").strip())

            # Extract article_id and volume from filename: Article_<id>_Volume_<v>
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
            st.warning(f"Skipped {filename}: {e}")
            continue

    df = pd.DataFrame(data)
    if not df.empty:
        df = df.sort_values(["volume", "article_id"], na_position="last").reset_index(drop=True)
    return df


def load_test_data(test_dir: Path,
                   stem_mode: str = "Porter Stemmer",
                   normalize: bool = False) -> pd.DataFrame:
    """Load test articles (whole test set, no volume filtering)."""
    test_data = []

    if not test_dir.exists():
        st.error(f"Test directory not found: {test_dir}")
        return pd.DataFrame()

    for filename in sorted(os.listdir(test_dir)):
        if filename.startswith('.') or filename.endswith('_label'):
            continue
        if not filename.startswith('Article_'):
            continue

        text_path = test_dir / filename
        label_path = test_dir / f"{filename}_label"

        if not text_path.is_file() or not label_path.is_file():
            continue

        try:
            text = text_path.read_text(encoding="utf-8", errors="ignore").strip()
            label = int(label_path.read_text(encoding="utf-8", errors="ignore").strip())

            m = re.search(r"Article_(\d+)", filename)
            article_id = int(m.group(1)) if m else None

            tokens = preprocess_text(text, stem_mode=stem_mode, normalize=normalize)

            test_data.append({
                "article_id": article_id,
                "filename": filename,
                "text": text,
                "label": label,
                "tokens": tokens,
                "token_count": len(tokens)
            })
        except Exception as e:
            st.warning(f"Skipped test file {filename}: {e}")
            continue

    df = pd.DataFrame(test_data).sort_values("article_id").reset_index(drop=True)
    return df


# ============================================================
# 3. NAIVE BAYES TRAINING
# ============================================================

def train_naive_bayes(df: pd.DataFrame,
                      class_names: dict,
                      alpha: float = 1.0):
    """
    Train a multinomial Naive Bayes text classifier.

    P(c)  = Nc / N
    P(w|c) = (count(w,c) + 1) / (sum_w count(w,c) + |V|)
    """
    all_tokens = [w for toks in df["tokens"] for w in toks]
    vocab = set(all_tokens)
    vocab_size = len(vocab)

    # Priors
    N = len(df)
    class_doc_counts = df["label"].value_counts().to_dict()
    class_priors = {c: class_doc_counts[c] / N for c in sorted(class_doc_counts)}

    # Word counts
    word_counts_per_class = defaultdict(Counter)
    total_words_per_class = defaultdict(int)

    for _, row in df.iterrows():
        c = row["label"]
        for w in row["tokens"]:
            word_counts_per_class[c][w] += 1
            total_words_per_class[c] += 1

    # P(w|c) with Laplace smoothing
    word_probs_per_class = {}
    for c in sorted(class_doc_counts):
        word_probs_per_class[c] = {}
        denominator = total_words_per_class[c] + alpha * vocab_size
        for w in vocab:
            numerator = word_counts_per_class[c][w] + alpha
            word_probs_per_class[c][w] = numerator / denominator

    model = {
        "vocabulary": vocab,
        "vocab_size": vocab_size,
        "class_priors": class_priors,
        "word_probs_per_class": word_probs_per_class,
        "total_words_per_class": total_words_per_class,
        "word_counts_per_class": word_counts_per_class,
        "class_names": class_names,
        "alpha": alpha,
    }
    return model


# ============================================================
# 4. PREDICTION
# ============================================================

def predict_naive_bayes(tokens, model, verbose=False):
    """
    P(c|d) ∝ P(c) * ∏ P(w_i | c)
    Computed in log10-space:
      log P(c|d) = log P(c) + Σ log P(w_i|c)
    """
    class_priors = model["class_priors"]
    word_probs_per_class = model["word_probs_per_class"]
    total_words_per_class = model["total_words_per_class"]
    vocab_size = model["vocab_size"]
    alpha = model.get("alpha", 1.0)
    class_names = model.get("class_names", {})

    class_log_probs = {}

    for c in class_priors:
        lp = np.log10(class_priors[c])
        denom_backoff = total_words_per_class[c] + alpha * vocab_size

        for w in tokens:
            pwc = word_probs_per_class[c].get(w, alpha / denom_backoff)
            lp += np.log10(pwc)

        class_log_probs[c] = lp

    # Argmax
    predicted_class = max(class_log_probs, key=class_log_probs.get)

    # Normalize (convert log10 to actual probs)
    max_log = max(class_log_probs.values())
    exp_probs = {c: np.exp((logp - max_log) * np.log(10)) for c, logp in class_log_probs.items()}
    total_exp = sum(exp_probs.values())
    class_probs_norm = {c: v / total_exp for c, v in exp_probs.items()}

    if verbose:
        st.write("Log10 scores and normalized probabilities:")
        for c in sorted(class_log_probs):
            st.write(
                f"Class {c} ({class_names[c]}): "
                f"log10 P(c|d) ~ {class_log_probs[c]:.2f}, "
                f"P(c|d) ~ {class_probs_norm[c]:.4f}"
            )

    return predicted_class, class_log_probs, class_probs_norm


# ============================================================
# 5. STREAMLIT APP
# ============================================================

def main():
    st.set_page_config(page_title="Part 5 – Text Classification", layout="wide")

    # ---------------- Header ----------------
    st.title("Part 5 \\ Text Classification")
    st.subheader("Naive Bayes classifier")

    # ---------------- Layout ----------------
    col_left, col_right = st.columns([3, 1])

    with col_right:
        # Content selection
        content_mode = st.radio(
            "Content scope:",
            options=["Content of one volume", "Content of all articles"],
            key="content_scope",
        )

        # Volume selection
        default_volume = 18
        volume = st.number_input(
            "Volume n°:",
            min_value=1,
            max_value=100,
            value=default_volume,
            step=1,
        )

        # Normalization checkbox (placeholder)
        normalize = st.checkbox("Normalization", value=False)

        # Stemmer selection
        stem_mode = st.selectbox(
            "Lemmatization and Stemming:",
            ["Porter Stemmer", "Snowball Stemmer"],
            index=0,
        )

        # Mode buttons (Visualization / Training / Testing)
        if "mode" not in st.session_state:
            st.session_state["mode"] = "Visualization"

        if st.button("Visualization"):
            st.session_state["mode"] = "Visualization"
        if st.button("Training"):
            st.session_state["mode"] = "Training"
        if st.button("Testing"):
            st.session_state["mode"] = "Testing"

        # Test article number (for Testing tab)
        test_article_no = st.number_input(
            "Test article n°:",
            min_value=1,
            max_value=1000,
            value=2,
            step=1,
        )

    # Paths (relative to app.py location)
    train_text_dir = Path("..") / "All-in-many"
    train_label_dir = Path("..") / "All-in-many_classification"
    test_dir = Path("..") / "All-in-many_classification_testing"

    # Scope param for loader
    scope = "one" if content_mode == "Content of one volume" else "all"
    volume_filter = int(volume) if scope == "one" else None

    # Load training data
    df_train = load_articles_and_labels(
        train_text_dir,
        train_label_dir,
        preprocess=True,
        stem_mode=stem_mode,
        normalize=normalize,
        volume=volume_filter,
        scope=scope,
    )

    class_names = {
        1: "Metaheuristics",
        2: "Machine & Deep Learning",
        3: "Hybrid: Metaheuristics + ML/DL",
        4: "Others",
    }

    if df_train.empty:
        with col_left:
            st.error("No training data loaded. Check paths and volume number.")
        return

    # Train model
    nb_model = train_naive_bayes(df_train, class_names, alpha=1.0)

    # ---------------- VISUALIZATION TAB ----------------
    with col_left:
        mode = st.session_state["mode"]

        if mode == "Visualization":
            st.markdown("### A. Visualization of articles and labels")

            st.write(
                f"Volume filter: "
                f"{'Volume ' + str(volume_filter) if scope == 'one' else 'All volumes'}"
            )

            # Table: Article number and label
            vis_df = df_train[["article_id", "label"]].copy()
            vis_df = vis_df.rename(
                columns={
                    "article_id": "N° Article",
                    "label": "N° label",
                }
            )
            vis_df["Label"] = vis_df["N° label"].map(class_names)

            st.dataframe(vis_df, use_container_width=True)

        # ---------------- TRAINING TAB ----------------
        elif mode == "Training":
            st.markdown("### B. Learning / estimating probabilities $P(c)$ and $P(w\\mid c)$")

            # ---- Class priors P(c) ----
            st.markdown("**Estimating the class probabilities $P(c)$**")

            priors_row = {
                "1st Class": nb_model["class_priors"].get(1, 0.0),
                "2nd Class": nb_model["class_priors"].get(2, 0.0),
                "3rd Class": nb_model["class_priors"].get(3, 0.0),
                "4th Class": nb_model["class_priors"].get(4, 0.0),
            }
            priors_df = pd.DataFrame([priors_row])
            st.dataframe(priors_df.style.format("{:.4f}"), use_container_width=True)

            # ---- Conditional probabilities P(w|c) ----
            st.markdown("**Estimating the conditional probabilities $P(w\\mid c)$**")

            # build global counts to pick most frequent words
            word_counts_global = Counter()
            for c, counter in nb_model["word_counts_per_class"].items():
                word_counts_global.update(counter)

            # top-k words
            top_k = 20
            most_common_words = [w for w, _ in word_counts_global.most_common(top_k)]

            rows = []
            for w in most_common_words:
                rows.append({
                    "P(w|c)": w,
                    "1st Class": nb_model["word_probs_per_class"][1].get(w, 0.0),
                    "2nd Class": nb_model["word_probs_per_class"][2].get(w, 0.0),
                    "3rd Class": nb_model["word_probs_per_class"][3].get(w, 0.0),
                    "4th Class": nb_model["word_probs_per_class"][4].get(w, 0.0),
                })

            cond_df = pd.DataFrame(rows)
            st.dataframe(cond_df.style.format({"1st Class": "{:.4f}",
                                               "2nd Class": "{:.4f}",
                                               "3rd Class": "{:.4f}",
                                               "4th Class": "{:.4f}"}),
                         use_container_width=True)

        # ---------------- TESTING TAB ----------------
        elif mode == "Testing":
            st.markdown("### C. Classifying document no. 2 from the test dataset (or another ID)")

            # Load test data with same preprocessing
            df_test = load_test_data(test_dir, stem_mode=stem_mode, normalize=normalize)
            if df_test.empty:
                st.error("No test data loaded.")
                return

            min_id = int(df_test["article_id"].min())
            max_id = int(df_test["article_id"].max())
            aid = int(np.clip(test_article_no, min_id, max_id))

            sample_row = df_test[df_test["article_id"] == aid]
            if sample_row.empty:
                st.error(f"Test article {aid} not found.")
                return
            sample_row = sample_row.iloc[0]

            tokens = sample_row["tokens"]
            true_label = sample_row["label"]

            st.text_area(
                "Test text",
                value=sample_row["text"],
                height=300,
            )

            pred_class, class_log_probs, class_probs = predict_naive_bayes(
                tokens, nb_model, verbose=False
            )

            # Detailed class probabilities for this article
            rows = []
            for c in sorted(class_names):
                rows.append({
                    "Class": c,
                    "Class Name": class_names[c],
                    "log10 P(c|d)": f"{class_log_probs[c]:.2f}",
                    "P(c|d)": f"{class_probs[c]:.4f}",
                    "Percent": f"{class_probs[c]*100:.2f}%",
                })
            detailed_one_df = pd.DataFrame(rows)
            st.dataframe(detailed_one_df, use_container_width=True)

            correct = (pred_class == true_label)
            result_str = (
                f"Classification result: class n°{pred_class}, "
                f"correct classification: class n°{true_label}"
            )
            if correct:
                st.success(result_str)
            else:
                st.error(result_str)

            # Overall accuracy on test set (same model)
            preds = []
            trues = []
            for _, r in df_test.iterrows():
                p, _, _ = predict_naive_bayes(r["tokens"], nb_model, verbose=False)
                preds.append(p)
                trues.append(r["label"])
            acc = sum(int(p == t) for p, t in zip(preds, trues)) / len(trues)

            st.markdown(f"**Accuracy:** {acc*100:.2f}%")

        else:
            st.write("Unknown mode.")


if __name__ == "__main__":
    main()
