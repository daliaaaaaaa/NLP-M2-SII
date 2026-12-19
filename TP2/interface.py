# interface.py
# Streamlit NLP mini-suite: Extraction, Display, Preprocessing, N-gram LM
# ----------------------------------------------------------------------
import math
import re
import time
from collections import Counter
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

# ---------- NLTK setup (downloads are silent) ----------
import nltk
for res in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    nltk.download(res, quiet=True)

from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer, WordNetLemmatizer

st.set_page_config(page_title="Interface NLP", page_icon="🧠", layout="wide")

# ---------- Small style polish ----------
st.markdown(
    """
<style>
.block-container{padding-top:1.2rem; padding-bottom:2rem;}
div[data-testid="stMetricValue"] {font-size: 1.1rem;}
textarea, .stTextInput>div>div>input {font-variant-ligatures: none;}
.stTabs [data-baseweb="tab-list"] {gap: 0.5rem;}
.stTabs [data-baseweb="tab"] {height: 2.4rem; padding: 0.5rem 0.9rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# Helpers
# ============================================================

@st.cache_data(show_spinner=False)
def fetch_html(url: str, timeout: int = 30) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NLP-Student/1.0)"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.text

def extract_visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg"]):
        tag.decompose()
    for bad in soup.select("[aria-hidden='true'], .sr-only, .visually-hidden"):
        bad.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join([ln for ln in lines if ln])

def springer_kind(url: str) -> str:
    path = urlparse(url).path
    if "/article/" in path:
        return "article"
    if re.search(r"/volumes-and-issues/\d", path):
        return "issue"
    if path.rstrip("/").endswith("/volumes-and-issues"):
        return "volumes_index"
    if "/volume/" in path or "/issue/" in path or "year=" in url:
        return "volume_or_issue"
    return "unknown"

# ---- JS rendering when needed ----
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

def fetch_html_js(url: str, wait_sec: int = 4) -> str:
    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--log-level=3")
    chrome_options.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(ChromeDriverManager().install(), options=chrome_options)
    try:
        driver.get(url)
        time.sleep(wait_sec)
        return driver.page_source
    finally:
        driver.quit()

@st.cache_data(show_spinner=False)
def springer_get_all_volumes(base_url: str):
    html = fetch_html(base_url)
    soup = BeautifulSoup(html, "lxml")
    items = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        text = a.get_text(" ", strip=True)
        if not text:
            continue
        if re.search(r"/volumes-and-issues/\d+(?:-\d+)?$", href) and (
            "Issue" in text or re.search(r"\bIssue\b|\bIssue\s+\d", text)
        ):
            items.append((text, urljoin(base_url, href)))
    if not items:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            text = a.get_text(" ", strip=True)
            if re.search(r"/volumes-and-issues(?:/\d+)?$", href) and "Volume" in text:
                items.append((text, urljoin(base_url, href)))
    # de-dup
    seen, result = set(), []
    for label, link in items:
        if link not in seen:
            result.append((label, link))
            seen.add(link)
    return result

@st.cache_data(show_spinner=False)
def springer_list_volumes_or_issues(volumes_url: str):
    return springer_get_all_volumes(volumes_url)

@st.cache_data(show_spinner=False)
def springer_list_articles(volume_or_issue_url: str):
    html = fetch_html(volume_or_issue_url)
    soup = BeautifulSoup(html, "lxml")
    arts = []
    for a in soup.select("h3 a[href*='/article/'], h2 a[href*='/article/']"):
        title = a.get_text(" ", strip=True)
        if title:
            arts.append((title, urljoin(volume_or_issue_url, a["href"])))
    if not arts:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/article/" in href:
                title = a.get_text(" ", strip=True)
                if title and len(title.split()) >= 3:
                    arts.append((title, urljoin(volume_or_issue_url, href)))
    # de-dup
    seen, out = set(), []
    for t, u in arts:
        if u not in seen:
            out.append((t, u))
            seen.add(u)
    return out

@st.cache_data(show_spinner=False)
def robust_article_links(page_url: str):
    try:
        html = fetch_html_js(page_url, wait_sec=5)
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        html = fetch_html(page_url)
        soup = BeautifulSoup(html, "lxml")
    results = []
    for sel in [
        'a.c-card__title',
        'a.c-card__link',
        'a[data-test="title-link"]',
        'a[data-track-action="view article"]',
    ]:
        for a in soup.select(sel):
            href = a.get("href", "")
            if not href:
                continue
            title = a.get_text(" ", strip=True)
            if title:
                results.append((title, urljoin(page_url, href)))
    if not results:
        for a in soup.select('ol[data-test="article-list"] a, ul[data-test="article-list"] a'):
            href = a.get("href", "")
            if not href:
                continue
            title = a.get_text(" ", strip=True)
            if title:
                results.append((title, urljoin(page_url, href)))
    if not results:
        for h in soup.select("h2 a, h3 a"):
            href = h.get("href", "")
            title = h.get_text(" ", strip=True)
            if href and title and len(title.split()) >= 3:
                results.append((title, urljoin(page_url, href)))
    if not results:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            title = a.get_text(" ", strip=True)
            if "/article" in href.lower() and title:
                results.append((title, urljoin(page_url, href)))
    # de-dup
    seen, out = set(), []
    for t, u in results:
        if u not in seen:
            out.append((t, u))
            seen.add(u)
    return out

@st.cache_data(show_spinner=False)
def extract_article_text(article_url: str) -> str:
    html = fetch_html(article_url)
    soup = BeautifulSoup(html, "lxml")
    parts = []
    selectors = [
        "section#Abs1", "div.c-article-section__content", "section.c-article-section",
        "div#body-ref", "div.c-article-body", "div#MainContent", "article", "main",
    ]
    for sel in selectors:
        for node in soup.select(sel):
            txt = node.get_text(" ", strip=True)
            if txt:
                parts.append(txt)
    if parts:
        return "\n\n".join(parts)
    # generic fallback
    paragraphs = soup.select("h1, h2, h3, p")
    if paragraphs:
        text = " ".join(el.get_text(" ", strip=True) for el in paragraphs)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 200:
            return text
    # trafilatura fallback
    try:
        import trafilatura
        extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
        if extracted and len(extracted) > 200:
            return extracted
    except Exception:
        pass
    return extract_visible_text(html)

# ============================================================
# NLP utilities
# ============================================================

TOKENIZERS = {
    "NLTK word_tokenize": lambda txt: word_tokenize(txt),
    "Regex (words & numbers)": lambda txt: RegexpTokenizer(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+(?:\.[0-9]+)?").tokenize(txt),
}

LEMM_STEM = {
    "Snowball (English stemmer)": lambda toks: [SnowballStemmer("english").stem(t) for t in toks],
    "Porter stemmer":             lambda toks: [PorterStemmer().stem(t) for t in toks],
    "Lancaster stemmer":          lambda toks: [LancasterStemmer().stem(t) for t in toks],
    "WordNet lemmatizer":         lambda toks: [WordNetLemmatizer().lemmatize(t) for t in toks],
}

def sentence_segment(text: str):
    try:
        return sent_tokenize(text)
    except LookupError:
        nltk.download("punkt", quiet=True)
        return sent_tokenize(text)

def make_ngrams(tokens, n):
    pad_left = ["<s>"] * (n - 1)
    pad_right = ["</s>"]
    seq = pad_left + tokens + pad_right
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]

def train_ngram(tokens, n=1):
    ngrams = make_ngrams(tokens, n)
    counts = Counter(ngrams)
    if n == 1:
        total = sum(counts.values())
        probs = {ng: c / total for ng, c in counts.items()}
        return counts, probs
    history_counts = Counter([ng[:-1] for ng in ngrams])
    probs = {ng: counts[ng] / history_counts[ng[:-1]] for ng in counts}
    return counts, probs

def sent_logprob(sentence, probs, n, vocab, k_smooth=1e-9):
    toks = TOKENIZERS["Regex (words & numbers)"](sentence.lower())
    toks = [t if t in vocab else "<unk>" for t in toks]
    ngrams = make_ngrams(toks, n)
    logp = 0.0
    for ng in ngrams:
        p = probs.get(ng)
        if p is None or p == 0:
            p = k_smooth
        logp += math.log(p)
    return logp

# ============================================================
# Session-state
# ============================================================
if "selected_text" not in st.session_state:
    st.session_state.selected_text = ""
if "springer_ctx" not in st.session_state:
    st.session_state.springer_ctx = {}
if "last_kind" not in st.session_state:
    st.session_state.last_kind = None
if "lm_model" not in st.session_state:
    st.session_state.lm_model = {"counts": None, "probs": None, "n": 1, "vocab": set()}

# ============================================================
# UI
# ============================================================
st.title("Interface NLP")

# ---------------- Part 1: Extraction ----------------
st.header("Part 1 – Text Extraction")

with st.container():
    url = st.text_input(
        "Text to be extracted from (e.g., Springer volumes-and-issues page)",
        placeholder="https://link.springer.com/journal/12065/volumes-and-issues",
        key="in_url",
    )
    col1, _ = st.columns([1, 3])
    with col1:
        extract_btn = st.button("Extract", type="primary", use_container_width=True)

    if extract_btn and url:
        try:
            kind = springer_kind(url)
            st.session_state.last_kind = kind
            if kind == "volumes_index":
                vlist = springer_list_volumes_or_issues(url)
                st.session_state.springer_ctx["volumes"] = vlist
                st.success(f"Springer page detected – {len(vlist)} volumes/issues found.")
            elif kind in ("volume_or_issue", "issue"):
                st.session_state.springer_ctx["volumes"] = []
                st.success("Issue/volume page detected.")
            elif kind == "article":
                st.session_state.springer_ctx["volumes"] = []
                st.success("Direct article detected.")
            else:
                st.session_state.springer_ctx["volumes"] = []
                st.success("Generic page – raw visible text will be used.")
        except Exception as e:
            st.error(f"Fetch/parse failed: {e}")

# ---------------- Part 2: Text Display (selection + button) ----------------
st.header("Part 2 – Text Display")

kind_display = st.session_state.get("last_kind") or (springer_kind(url) if url else "unknown")

display_mode = st.radio(
    "Choose content to display:",
    options=["Content of one article", "Content of one volume", "Content of all articles"],
    index=1 if kind_display in ("volumes_index", "volume_or_issue", "issue") else 0,
    horizontal=False,
    key="display_mode",
)

vols = st.session_state.springer_ctx.get("volumes", [])
arts = []
pick_a_label = None
target_url = url  # default to the input URL

# For "volumes_index": pick a volume/issue, then possibly pick article
if kind_display == "volumes_index" and vols:
    labels = [lbl for lbl, _ in vols]
    pick_v = st.selectbox("Pick volume/issue", labels, index=0, key="pick_volume")
    _, vol_url = vols[labels.index(pick_v)]
    target_url = vol_url
    arts = springer_list_articles(vol_url) or robust_article_links(vol_url)

    if display_mode == "Content of one article":
        titles = [t for t, _ in arts] if arts else []
        pick_a_label = st.selectbox("Pick article", titles, index=0, key="pick_article_vol") if titles else None

elif kind_display in ("volume_or_issue", "issue") and url:
    arts = springer_list_articles(url) or robust_article_links(url)
    if display_mode == "Content of one article":
        titles = [t for t, _ in arts] if arts else []
        pick_a_label = st.selectbox("Pick article", titles, index=0, key="pick_article_issue") if titles else None

# Display button (authoritative)
disp_col1, _ = st.columns([1, 3])
with disp_col1:
    show_btn = st.button("Display", use_container_width=True)

if show_btn and target_url:
    try:
        kd = kind_display
        content_text = ""

        if kd == "volumes_index" and vols:
            if display_mode == "Content of one volume":
                if arts:
                    pieces = [f"### {t}\n\n{extract_article_text(u)}" for t, u in arts]
                    content_text = "\n\n---\n\n".join(pieces)
                else:
                    content_text = extract_visible_text(fetch_html(target_url))

            elif display_mode == "Content of one article":
                if arts and pick_a_label:
                    titles = [t for t, _ in arts]
                    _, aurl = arts[titles.index(pick_a_label)]
                    content_text = extract_article_text(aurl)
                else:
                    content_text = extract_visible_text(fetch_html(target_url))

            else:  # all articles across all volumes in the found list (heavy)
                pieces = []
                for _, vurl in vols:
                    arts_all = springer_list_articles(vurl) or robust_article_links(vurl)
                    for title, aurl in arts_all:
                        pieces.append(f"### {title}\n\n{extract_article_text(aurl)}")
                content_text = "\n\n---\n\n".join(pieces)

        elif kd in ("volume_or_issue", "issue"):
            if display_mode == "Content of one volume":
                if arts:
                    pieces = [f"### {t}\n\n{extract_article_text(u)}" for t, u in arts]
                    content_text = "\n\n---\n\n".join(pieces)
                else:
                    content_text = extract_visible_text(fetch_html(target_url))

            elif display_mode == "Content of one article":
                if arts and pick_a_label:
                    titles = [t for t, _ in arts]
                    _, aurl = arts[titles.index(pick_a_label)]
                    content_text = extract_article_text(aurl)
                else:
                    content_text = extract_visible_text(fetch_html(target_url))

            else:  # Content of all articles on this issue page only
                if arts:
                    pieces = [f"### {t}\n\n{extract_article_text(u)}" for t, u in arts]
                    content_text = "\n\n---\n\n".join(pieces)
                else:
                    content_text = extract_visible_text(fetch_html(target_url))

        else:
            # unknown/article/generic
            if springer_kind(target_url) == "article":
                content_text = extract_article_text(target_url)
            else:
                content_text = extract_visible_text(fetch_html(target_url))

        # >>> CRITICAL: write the authoritative text <<<
        st.session_state.selected_text = content_text or ""
        if st.session_state.selected_text:
            st.success("Text displayed and locked for downstream steps.")
        else:
            st.warning("No text extracted; please try another selection.")
    except Exception as e:
        st.error(f"Display error: {e}")

# Always show what’s currently locked
st.text_area("Content", value=st.session_state.selected_text, height=260, key="content_box", disabled=True)

# ---------------- Part 3: Preprocessing ----------------
st.header("Part 3 – Text Preprocessing")

if not st.session_state.selected_text:
    st.info("Pick and display text above first.")
else:
    raw_text = st.session_state.selected_text

    tab_tok, tab_norm, tab_sent = st.tabs(["Tokenization", "Lemmatization & Stemming", "Sentence Segmentation"])

    with tab_tok:
        st.subheader("Tokenization")
        colL, colR = st.columns([1, 2])
        with colL:
            tok_choice = st.selectbox("Tokenizer", list(TOKENIZERS.keys()), index=1, key="tok_choice")
            run_tok = st.button("Run tokenization", key="btn_tok")
        with colR:
            st.markdown("**Before (raw preview)**")
            st.code(raw_text[:800] + ("..." if len(raw_text) > 800 else ""), language="markdown")
            if run_tok:
                toks = TOKENIZERS[tok_choice](raw_text)
                st.markdown("**After (token list preview)**")
                st.code(toks[:400], language="python")
                st.caption(f"Total tokens: {len(toks)}")
                st.session_state["_last_tokens"] = toks

    with tab_norm:
        st.subheader("Normalization")
        colL, colR = st.columns([1, 2])
        with colL:
            tok_choice2 = st.selectbox("Tokenizer", list(TOKENIZERS.keys()), index=1, key="tok_choice2")
            norm_choice = st.selectbox("Lemmatization / Stemming", list(LEMM_STEM.keys()), index=0, key="norm_choice")
            run_norm = st.button("Normalize", key="btn_norm")
        with colR:
            if run_norm:
                toks2 = [t.lower() for t in TOKENIZERS[tok_choice2](raw_text)]
                normed = LEMM_STEM[norm_choice](toks2)
                st.markdown("**Before → tokens (lowercased)**")
                st.code(toks2[:400], language="python")
                st.markdown("**After → normalized tokens (preview)**")
                st.code(normed[:400], language="python")
                st.caption(f"Vocabulary size: {len(set(normed))}")
                st.session_state["_last_tokens_normed"] = normed
            else:
                st.info("Choose methods and click Normalize.")

    with tab_sent:
        st.subheader("Sentence Segmentation")
        run_sent = st.button("Segment", key="btn_sent")
        if run_sent:
            sents = sentence_segment(raw_text)
            df = pd.DataFrame({"#": range(1, len(sents) + 1), "Sentence": sents})
            st.dataframe(df, use_container_width=True, height=240)
            st.caption(f"Total sentences: {len(sents)}")
        else:
            st.info("Click Segment to list sentences.")

# ---------------- Part 4: N-Gram LM ----------------
st.header("Part 4 – N-Gram Language Model")

if not st.session_state.selected_text:
    st.info("Pick and display text above first.")
else:
    colLM1, colLM2 = st.columns([1.2, 2])
    with colLM1:
        n_choice = st.selectbox("Model (N-gram)", ["Unigram", "Bigram", "Trigram"], index=1, key="ngram_choice")
        gen_btn = st.button("Generate model", type="primary")
    with colLM2:
        table_placeholder = st.empty()

    if gen_btn:
        base_tokens = [t.lower() for t in TOKENIZERS["Regex (words & numbers)"](st.session_state.selected_text)]
        if not base_tokens:
            st.warning("No tokens found to train LM.")
        else:
            n = {"Unigram": 1, "Bigram": 2, "Trigram": 3}[n_choice]
            counts, probs = train_ngram(base_tokens, n=n)
            vocab = set(base_tokens) | {"<unk>", "<s>", "</s>"}

            st.session_state.lm_model = {"counts": counts, "probs": probs, "n": n, "vocab": vocab}

            rows = []
            # fewer rows for bi/tri to keep UI snappy
            limit = 2000 if n == 1 else 500
            for ng, c in counts.most_common(limit):
                p = probs.get(ng, 0.0)
                ng_str = " ".join(list(ng))
                rows.append((ng_str, c, round(p, 6)))
            df = pd.DataFrame(
                rows,
                columns=[
                    f"N-Gram ({n_choice.lower()})",
                    "Frequency",
                    "Probability P(w)" if n == 1 else "Probability P(wₙ|history)",
                ],
            )
            table_placeholder.dataframe(df, use_container_width=True, height=360)
            st.success("Language model built.")

    # ---- Test sentence (restored) ----
    st.markdown("---")
    st.subheader("Test sentence")
    colTS1, colTS2 = st.columns([2, 1])
    with colTS1:
        test_sentence = st.text_input("Enter a test sentence")
    with colTS2:
        compute_btn = st.button("Compute log-probability", key="compute_raw")

    if compute_btn:
        model = st.session_state.lm_model
        if not model["probs"]:
            st.warning("Generate a model first.")
        elif not test_sentence.strip():
            st.info("Enter a sentence to evaluate.")
        else:
            lp = sent_logprob(test_sentence.lower(), model["probs"], model["n"], model["vocab"])
            st.metric("Log-probability (raw)", f"{lp:.4f}")
            st.caption("Higher (less negative) ⇒ more likely under the current model. Uses <unk> + small add-k smoothing.")

# ============================================================
# Unigram Bigram Trigram functions
def unigram_stats(tokens: list):
    """
    Return list of (token, frequency, probability) for unigrams.
    Sorted by descending frequency.
    """
    if not tokens:
        return []
    counts = Counter(tokens)
    total = sum(counts.values())
    probs = {t: c / total for t, c in counts.items()}
    return sorted([(t, counts[t], probs[t]) for t in counts], key=lambda x: x[1], reverse=True)


def bigram_stats(tokens: list):
    """
    Return list of (bigram_tuple, frequency, P(w2|w1)) for bigrams.
    bigram_tuple is (w1, w2). Sorted by descending frequency.
    """
    if len(tokens) < 2:
        return []
    bigrams = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
    counts_bi = Counter(bigrams)
    counts_uni = Counter(tokens)
    probs = {bg: counts_bi[bg] / counts_uni[bg[0]] for bg in counts_bi}
    return sorted([(bg, counts_bi[bg], probs[bg]) for bg in counts_bi], key=lambda x: x[1], reverse=True)


def trigram_stats(tokens: list):
    """
    Return list of (trigram_tuple, frequency, P(w3|w1,w2)) for trigrams.
    trigram_tuple is (w1, w2, w3). Sorted by descending frequency.
    """
    if len(tokens) < 3:
        return []
    trigrams = [(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)]
    counts_tri = Counter(trigrams)
    bigrams_from_tokens = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
    counts_bi = Counter(bigrams_from_tokens)
    probs = {}
    for tri, c in counts_tri.items():
        history = tri[:2]
        denom = counts_bi.get(history, 0)
        probs[tri] = (c / denom) if denom > 0 else 0.0
    return sorted([(tri, counts_tri[tri], probs[tri]) for tri in counts_tri], key=lambda x: x[1], reverse=True)

def interpolation(tokens: list, ctx: list = None, lambda1: float = 0.0, lambda2: float = 0.4, lambda3: float = 0.6):
    """
    Return a list of candidate next words with (word, frequency, interpolated_probability)
    using linear interpolation of unigram, bigram and trigram probabilities.

    - tokens: corpus token list used to estimate counts and probabilities
    - ctx: optional context list; if provided, the last two items are used as history (w1,w2).
           If not provided, the last two tokens of `tokens` are used as history.
    - lambda1, lambda2, lambda3: interpolation weights for unigram, bigram, trigram
      (they will be normalized if they don't sum to 1).

    The return value is a list sorted by descending interpolated_probability.
    """
    if not tokens:
        return []

    # Build counts
    uni_counts = Counter(tokens)
    total_unigrams = sum(uni_counts.values()) or 1
    bi_counts = Counter((tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1))
    tri_counts = Counter((tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2))

    # Build probabilities
    unigram_prob = {w: c / total_unigrams for w, c in uni_counts.items()}

    bigram_prob = {}
    for (w1, w2), c in bi_counts.items():
        denom = uni_counts.get(w1, 0)
        bigram_prob[(w1, w2)] = (c / denom) if denom > 0 else 0.0

    trigram_prob = {}
    for (w1, w2, w3), c in tri_counts.items():
        denom = bi_counts.get((w1, w2), 0)
        trigram_prob[(w1, w2, w3)] = (c / denom) if denom > 0 else 0.0

    # Determine history (w1, w2)
    if ctx and len(ctx) >= 2:
        w1, w2 = ctx[-2], ctx[-1]
    else:
        if len(tokens) >= 2:
            w1, w2 = tokens[-2], tokens[-1]
        else:
            return unigram_stats(tokens)

    # Candidate next words: words seen in unigram/bigram/trigram contexts
    candidates = set()
    for (a, b) in bi_counts:
        if a == w2:
            candidates.add(b)
    for (a, b, c) in tri_counts:
        if a == w1 and b == w2:
            candidates.add(c)
    candidates.update(uni_counts.keys())

    results = []
    for w3 in candidates:
        p_uni = unigram_prob.get(w3, 0.0)
        p_bi = bigram_prob.get((w2, w3), 0.0)
        p_tri = trigram_prob.get((w1, w2, w3), 0.0)
        p_interp = lambda1 * p_uni + lambda2 * p_bi + lambda3 * p_tri
        freq = tri_counts.get((w1, w2, w3), bi_counts.get((w2, w3), uni_counts.get(w3, 0)))
        results.append((w3, int(freq), float(p_interp)))

    # sort by interpolated probability descending, then by frequency
    results.sort(key=lambda x: (x[2], x[1]), reverse=True)
    return results

# ============================================================
#  Part 5 :Type Something automatically predict the next word

st.header("Part 5 – Language Model Prediction")
st.subheader("Type Something to Automatically Predict the Next Word")
col5a, col5b = st.columns([2, 1])
with col5a:
    two_word_ctx = st.text_input("Enter two-word context (e.g., 'deep learning')", key="two_word_ctx")
with col5b:
    predict_btn = st.button("Predict next word", key="predict_next_btn")
    if predict_btn:
        if not two_word_ctx or not two_word_ctx.strip():
            st.info("Enter a two- or three-word context first.")
        else:
            toks_ctx = TOKENIZERS["Regex (words & numbers)"](two_word_ctx.lower())
            if len(toks_ctx) == 2:
                # Bigram prediction: use last word as history w1 -> predict w2
                base_tokens = [t.lower() for t in TOKENIZERS["Regex (words & numbers)"](st.session_state.selected_text)]
                if not base_tokens:
                    st.warning("No tokens available from text to build a bigram model.")
                if not base_tokens:
                    st.warning("No tokens available from text to build a bigram model.")
                else:
                    # compute bigram statistics using the helper
                    bi_stats = bigram_stats(base_tokens)  # returns list of ( (w1,w2), freq, P(w2|w1) )
                    history = toks_ctx[-1]
                    # filter candidates where history == w1
                    candidates = [(bg[1], freq, prob) for (bg, freq, prob) in bi_stats if bg[0] == history]
                    if not candidates:
                        st.warning("No predictions found for that history. Try a different context.")
                    else:
                        # sort by probability (already roughly sorted by freq, but sort explicitly)
                        candidates.sort(key=lambda x: x[2], reverse=True)
                        top_k = candidates[:20]
                        df_preds = pd.DataFrame(top_k, columns=["Next word", "Count", "Probability"])
                        st.dataframe(df_preds, use_container_width=True, height=280)
                        st.success("Top next-word predictions (bigram stats).")
            elif len(toks_ctx) == 3:
                #Interpolation prediction: use last two words as history w1,w2 -> predict w3
                base_tokens = [t.lower() for t in TOKENIZERS["Regex (words & numbers)"](st.session_state.selected_text)]
                if not base_tokens:
                    st.warning("No tokens available from text to build models.")
                else:
                    # compute interpolation and diplay top 5 words
                    interp_results = interpolation(base_tokens, ctx=toks_ctx[-2:], lambda1=0.2, lambda2=0.3, lambda3=0.5)
                    if not interp_results:
                        st.warning("No predictions found for that history. Try a different context.")
                    else:
                        top_k = interp_results[:20]
                        df_preds = pd.DataFrame(top_k, columns=["Next word", "Count", "Interpolated Probability"])
                        st.dataframe(df_preds, use_container_width=True, height=280)
                        st.success("Top next-word predictions (interpolation).")