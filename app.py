"""Customer review analyzer: sentiment and fake-review risk (Streamlit).

Combines the pandas notebook and the PySpark notebook into one app.

Run locally (put your CSV in the same folder):
    pip install streamlit pandas numpy scipy scikit-learn lightgbm matplotlib seaborn joblib
    streamlit run app.py

Run in Google Colab:
    !pip install -q streamlit lightgbm
    !streamlit run app.py --server.headless true &> streamlit.log &
    from google.colab.output import eval_js
    print(eval_js("google.colab.kernel.proxyPort(8501)"))
"""

import csv
import html
import io
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from lightgbm import LGBMClassifier
except (ImportError, OSError):
    LGBMClassifier = None

HOLDOUT_SEED = 100
RANDOM_STATE = 42
MAX_F1_DROP = 0.01

BASE_FEATURES = ["word_count", "char_length", "exclamation_count", "caps_ratio", "question_count"]
ALL_FEATURES = BASE_FEATURES + ["digit_count", "caps_word_count", "avg_word_len",
                                "unique_word_ratio", "hype_word_count", "exclam_per_word"]
FEATURE_SETS = {"5 features": BASE_FEATURES, "11 features": ALL_FEATURES}
HYPE_WORDS = {"amazing", "awesome", "excellent", "perfect", "incredible", "fantastic", "love",
              "best", "wonderful", "terrible", "horrible", "worst", "awful", "disappointing"}
SENTIMENT_NAMES = ["Negative", "Neutral", "Positive"]
FAKE_NAMES = ["Real", "Fake"]
FAKE_MAP = {**dict.fromkeys(["cg", "fake", "spam", "1", "1.0", "true", "yes"], 1),
            **dict.fromkeys(["or", "real", "genuine", "0", "0.0", "false", "no"], 0)}
# Works for both public_reviews_dataset_cleaned.csv and reviews_full_merged.csv
COLUMN_ALIASES = {
    "text": ["review_text"],
    "title": ["review_title"],
    "rating": ["review_rating", "star_rating"],
    "user": ["reviewer_id", "user_id"],
    "fake": ["reviewer_classified_fake", "is_fake_review"],
}


# ---------------------------------------------------------------- data loading
def read_tolerant(handle):
    """Row-by-row parser for malformed CSVs: pads or truncates bad rows."""
    csv.field_size_limit(10_000_000)
    reader = csv.reader(handle, skipinitialspace=True)
    headers = next(reader)
    n = len(headers)
    rows = [(row + [None] * n)[:n] for row in reader]
    return pd.DataFrame(rows, columns=headers).replace("", np.nan)


@st.cache_resource(show_spinner="Loading CSV...", max_entries=2)
def load_csv(source_key, _source):
    try:
        return pd.read_csv(_source, low_memory=False), False
    except (pd.errors.ParserError, UnicodeDecodeError):
        if isinstance(_source, (str, Path)):
            with open(_source, encoding="utf-8", errors="replace", newline="") as f:
                return read_tolerant(f), True
        _source.seek(0)
        text = _source.getvalue().decode("utf-8", errors="replace")
        return read_tolerant(io.StringIO(text)), True


def find_columns(df):
    return {role: next((c for c in names if c in df.columns), None)
            for role, names in COLUMN_ALIASES.items()}


@st.cache_data(show_spinner="Profiling data...")
def profile(source_key, _df):
    missing = _df.isna().sum()
    missing = pd.DataFrame({"Missing": missing, "Percent": (missing / len(_df) * 100).round(2)})
    text = _df["review_text"].dropna().astype(str)
    lengths = pd.DataFrame({"characters": text.str.len(), "words": text.str.split().str.len()})
    return (missing[missing["Missing"] > 0].sort_values("Missing", ascending=False),
            int(_df.duplicated().sum()),
            lengths.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1),
            lengths["words"],
            _df.describe().T.round(2),
            _df.describe(exclude="number").T.astype(str))


# ---------------------------------------------------------------- cleaning and features
def light_clean(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tfidf_clean(text):
    text = re.sub("[\u2018\u2019]", "'", text.lower())  # keep "don't" as one word
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def add_features(frame):
    out = frame.copy()
    raw = out["full_review_text"]
    words = raw.str.findall(r"\b[\w']+\b")
    lower = words.map(lambda t: [w.lower() for w in t])
    out["char_length"] = raw.str.len()
    out["word_count"] = raw.str.split().str.len()
    out["exclamation_count"] = raw.str.count("!")
    out["question_count"] = raw.str.count(r"\?")
    out["caps_ratio"] = raw.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    out["digit_count"] = raw.str.count(r"\d")
    out["caps_word_count"] = raw.str.count(r"\b[A-Z]{2,}\b")
    out["avg_word_len"] = words.map(lambda t: sum(map(len, t)) / len(t) if t else 0.0)
    out["unique_word_ratio"] = lower.map(lambda t: len(set(t)) / max(len(t), 1))
    out["hype_word_count"] = lower.map(lambda t: sum(w in HYPE_WORDS for w in t))
    out["exclam_per_word"] = out["exclamation_count"] / out["word_count"].clip(lower=1)
    return out


@st.cache_resource(show_spinner="Cleaning reviews and building features...", max_entries=2)
def clean_reviews(source_key, _df):
    cols = find_columns(_df)
    steps = [("Raw rows", len(_df))]

    df = _df.dropna(subset=[cols["text"]])
    text = df[cols["text"]].astype(str).str.strip()
    df, text = df[text != ""], text[text != ""]
    title = (df[cols["title"]].fillna("").astype(str).str.strip()
             if cols["title"] else pd.Series("", index=df.index))
    out = pd.DataFrame({"full_review_text": (title + " " + text).str.strip()})
    steps.append(("Has review text", len(out)))

    out["rating"] = pd.to_numeric(df[cols["rating"]], errors="coerce")
    ids = df[cols["user"]].astype("string") if cols["user"] else pd.Series(pd.NA, index=df.index, dtype="string")
    missing_ids = pd.Series("row_" + df.index.astype(str), index=df.index)
    out["group"] = ids.fillna(missing_ids).astype(str)
    if cols["fake"]:
        out["is_fake"] = df[cols["fake"]].astype(str).str.lower().str.strip().map(FAKE_MAP)

    out = out[out["full_review_text"].str.split().str.len() >= 2]
    steps.append(("At least 2 words", len(out)))

    out["text_tfidf"] = out["full_review_text"].map(light_clean).map(tfidf_clean)
    out = out[(out["text_tfidf"] != "") & out["rating"].between(1, 5)]
    steps.append(("Usable text and rating 1-5", len(out)))

    if cols["fake"]:
        out = out.dropna(subset=["is_fake"])
        out = out[out.groupby("text_tfidf")["is_fake"].transform("nunique") == 1]
        out["is_fake"] = out["is_fake"].astype(int)
        steps.append(("No conflicting fake labels", len(out)))

    out = out.drop_duplicates(subset="text_tfidf").reset_index(drop=True)
    steps.append(("Unique text", len(out)))

    out["sentiment"] = np.select([out["rating"] <= 2, out["rating"] >= 4], [0, 2], default=1)
    return add_features(out), pd.DataFrame(steps, columns=["Step", "Rows"])


def sample_groups(df, max_rows):
    """Sample whole reviewers so no reviewer is split apart."""
    if max_rows is None or len(df) <= max_rows:
        return df
    groups = df["group"].unique()
    rng = np.random.default_rng(RANDOM_STATE)
    keep = rng.choice(groups, size=max(1, int(len(groups) * max_rows / len(df))), replace=False)
    return df[df["group"].isin(set(keep))].reset_index(drop=True)


def split_holdout(df, target):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=HOLDOUT_SEED)
    dev_idx, hold_idx = next(splitter.split(df, df[target], groups=df["group"]))
    dev, hold = df.iloc[dev_idx].reset_index(drop=True), df.iloc[hold_idx].reset_index(drop=True)
    assert set(dev["group"]).isdisjoint(hold["group"]), "Group leakage!"
    assert set(dev["text_tfidf"]).isdisjoint(hold["text_tfidf"]), "Text leakage!"
    return dev, hold


def build_matrices(train, test, num_cols, vocab, min_df, scaler_kind, max_df=1.0):
    """Fit TF-IDF and the scaler on the training part only."""
    vec = TfidfVectorizer(max_features=vocab, ngram_range=(1, 2), min_df=min_df, max_df=max_df,
                          sublinear_tf=True, dtype=np.float32)
    x_train_text = vec.fit_transform(train["text_tfidf"])
    scaler = MinMaxScaler() if scaler_kind == "minmax" else StandardScaler()
    x_train_num = scaler.fit_transform(train[num_cols].astype(float))
    stages = (vec, scaler, num_cols)
    x_train = hstack([x_train_text, csr_matrix(clip(scaler, x_train_num))]).tocsr()
    return x_train, transform(stages, test), stages


def clip(scaler, values):
    # Naive Bayes needs non-negative inputs
    return np.clip(values, 0, 1) if isinstance(scaler, MinMaxScaler) else values


def transform(stages, frame):
    vec, scaler, num_cols = stages
    numbers = clip(scaler, scaler.transform(frame[num_cols].astype(float)))
    return hstack([vec.transform(frame["text_tfidf"]), csr_matrix(numbers)]).tocsr()


# ---------------------------------------------------------------- sentiment
def fit_sentiment_model(cfg, x, y):
    counts = np.bincount(y, minlength=3)
    # power 1.0 = fully balanced, 0.5 = partial, 0.0 = no weighting
    weights = (len(y) / (3 * np.maximum(counts, 1))) ** cfg["weight_power"]
    if cfg["model"] == "Logistic Regression":
        model = LogisticRegression(C=cfg["param"], max_iter=300, random_state=RANDOM_STATE)
    else:
        model = MultinomialNB(alpha=cfg["param"])
    return model.fit(x, y, sample_weight=weights[y])


def cross_validate(dev, configs, folds, progress, label):
    y = dev["sentiment"].to_numpy()
    probs = [np.zeros((len(dev), 3)) for _ in configs]
    groups = {}
    for i, c in enumerate(configs):
        groups.setdefault((c["vocab"], c["min_df"], c["features"]), []).append(i)

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    splits = list(splitter.split(dev, y, groups=dev["group"]))
    done, total = 0, len(groups) * folds
    for (vocab, min_df, features), members in groups.items():
        for tr, va in splits:
            progress.progress(done / total, text=f"{label}: fit {done + 1} of {total}")
            x_tr, x_va, _ = build_matrices(dev.iloc[tr], dev.iloc[va], FEATURE_SETS[features],
                                           vocab, min_df, "minmax")
            for i in members:
                model = fit_sentiment_model(configs[i], x_tr, y[tr])
                probs[i][np.ix_(va, model.classes_)] = model.predict_proba(x_va)
            done += 1

    rows = []
    for cfg, p in zip(configs, probs):
        pred = p.argmax(axis=1)
        rows.append({**cfg,
                     "Accuracy": accuracy_score(y, pred),
                     "Macro_F1": f1_score(y, pred, average="macro"),
                     "Neutral_F1": f1_score(y, pred, labels=[1], average="macro"),
                     "ROC_AUC": roc_auc_score(y, p, multi_class="ovr")})
    return pd.DataFrame(rows)


CONFIG_KEYS = ["model", "param", "weight_power", "vocab", "min_df", "features"]


def train_sentiment(data, max_rows, folds, tune, progress):
    df = sample_groups(data, max_rows)
    dev, hold = split_holdout(df, "sentiment")
    lr = {"model": "Logistic Regression", "param": 1.0, "weight_power": 1.0,
          "vocab": 15000, "min_df": 5, "features": "5 features"}
    nb = {**lr, "model": "Naive Bayes", "param": 0.5, "weight_power": 0.0}

    configs = [lr, nb]
    if tune:  # step 1: model, regularisation, class-weight strength
        configs += [{**lr, "param": c, "weight_power": w} for c in (1.0, 0.1) for w in (0.5, 1.0)
                    if not (c == 1.0 and w == 1.0)]
        configs += [{**nb, "param": a, "weight_power": w} for a in (0.5, 1.0) for w in (0.0, 0.5)
                    if not (a == 0.5 and w == 0.0)]
    table = cross_validate(dev, configs, folds, progress, "Comparing models")

    baseline = table.iloc[:2].sort_values("Macro_F1", ascending=False).iloc[0]
    floor = baseline["Macro_F1"] - MAX_F1_DROP

    def pick(t):
        return t[t["Macro_F1"] >= floor].sort_values(["Accuracy", "Macro_F1"], ascending=False).iloc[0]

    if tune:  # step 2: vocabulary size and numeric features
        first = {k: pick(table)[k] for k in CONFIG_KEYS}
        step2 = [{**first, "vocab": v, "min_df": m, "features": f}
                 for v, m in ((15000, 5), (30000, 3)) for f in FEATURE_SETS]
        table = pd.concat([table, cross_validate(dev, step2, folds, progress, "Tuning features")])
        table = table.drop_duplicates(subset=CONFIG_KEYS).reset_index(drop=True)
        best = {k: pick(table)[k] for k in CONFIG_KEYS}
    else:
        best = {k: baseline[k] for k in CONFIG_KEYS}

    progress.progress(1.0, text="Training the final model and testing on the holdout")
    x_dev, x_hold, stages = build_matrices(dev, hold, FEATURE_SETS[best["features"]],
                                           int(best["vocab"]), int(best["min_df"]), "minmax")
    model = fit_sentiment_model(best, x_dev, dev["sentiment"].to_numpy())
    return {"table": table, "best": best, "model": model, "stages": stages,
            "y": hold["sentiment"].to_numpy(), "pred": model.predict(x_hold),
            "dev_rows": len(dev), "hold_rows": len(hold)}


# ---------------------------------------------------------------- fake-review risk
def make_fake_models(seed, final=False):
    """final=True gives the larger settings used for the holdout model."""
    models = {"lr": LogisticRegression(max_iter=350 if final else 250, class_weight="balanced", random_state=seed)}
    if LGBMClassifier is not None:
        models["lgbm"] = LGBMClassifier(
            n_estimators=100 if final else 70, learning_rate=0.12, num_leaves=31, max_bin=63, colsample_bytree=0.15,
            subsample=0.8, subsample_freq=1, class_weight="balanced", random_state=seed,
            n_jobs=-1, verbose=-1)
    models["rf"] = RandomForestClassifier(
        n_estimators=70 if final else 50, max_depth=24 if final else 20, max_features="sqrt", max_samples=0.25, min_samples_split=5,
        min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)
    return models


MODEL_LABELS = {"lr": "Logistic Regression", "lgbm": "LightGBM", "rf": "Random Forest"}


def scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, p)}


def train_fake(data, max_rows, folds, cv_fraction, progress):
    df = sample_groups(data, max_rows)
    dev, hold = split_holdout(df, "is_fake")
    cv_df = sample_groups(dev, int(len(dev) * cv_fraction))
    y = cv_df["is_fake"].to_numpy()

    oof = {k: np.zeros(len(cv_df)) for k in make_fake_models(0)}
    records = []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr, va) in enumerate(splitter.split(cv_df, y, groups=cv_df["group"]), 1):
        x_tr, x_va, _ = build_matrices(cv_df.iloc[tr], cv_df.iloc[va], ALL_FEATURES, 12000, 5, "standard", max_df=0.90)
        for key, model in make_fake_models(RANDOM_STATE + fold).items():
            progress.progress((fold - 1) / (folds + 1), text=f"Fold {fold}/{folds}: {MODEL_LABELS[key]}")
            model.fit(x_tr, y[tr])
            p_tr, p_va = model.predict_proba(x_tr)[:, 1], model.predict_proba(x_va)[:, 1]
            oof[key][va] = p_va
            records.append({"Model": MODEL_LABELS[key],
                            "Train_F1": f1_score(y[tr], p_tr >= 0.5), "Val_F1": f1_score(y[va], p_va >= 0.5),
                            "Train_AUC": roc_auc_score(y[tr], p_tr), "Val_AUC": roc_auc_score(y[va], p_va)})

    overfit = pd.DataFrame(records).groupby("Model").mean()
    overfit["F1_gap"] = overfit["Train_F1"] - overfit["Val_F1"]
    overfit["AUC_gap"] = overfit["Train_AUC"] - overfit["Val_AUC"]

    # candidates: each base model, plus soft-voting hybrids with Logistic Regression
    candidates = {MODEL_LABELS[k]: {k: 1.0} for k in oof}
    for tree in [k for k in oof if k != "lr"]:
        for w in (0.3, 0.5, 0.7):
            name = f"Hybrid LR+{MODEL_LABELS[tree]} ({w} / {round(1 - w, 1)})"
            candidates[name] = {"lr": w, tree: 1 - w}

    def blend(weights, probs):
        return sum(w * probs[k] for k, w in weights.items())

    table = pd.DataFrame([{"Candidate": n, **scores(y, blend(w, oof))} for n, w in candidates.items()])
    table = table.sort_values(["ROC_AUC", "F1"], ascending=False).reset_index(drop=True)
    winner = table.loc[0, "Candidate"]
    weights = candidates[winner]
    oof_winner = blend(weights, oof)
    threshold = max(np.arange(0.35, 0.71, 0.05).round(2), key=lambda t: f1_score(y, oof_winner >= t))

    progress.progress(folds / (folds + 1), text="Training the winner and testing on the holdout")
    x_dev, x_hold, stages = build_matrices(dev, hold, ALL_FEATURES, 20000, 5, "standard", max_df=0.90)
    models = {k: m.fit(x_dev, dev["is_fake"]) for k, m in make_fake_models(RANDOM_STATE, final=True).items() if k in weights}
    p_hold = blend(weights, {k: m.predict_proba(x_hold)[:, 1] for k, m in models.items()})
    y_hold = hold["is_fake"].to_numpy()
    progress.progress(1.0, text="Done")
    return {"table": table, "overfit": overfit, "winner": winner, "weights": weights,
            "threshold": float(threshold), "models": models, "stages": stages,
            "y": y_hold, "p": p_hold, "pred": (p_hold >= threshold).astype(int),
            "metrics": scores(y_hold, p_hold, threshold),
            "dev_rows": len(dev), "hold_rows": len(hold), "cv_rows": len(cv_df)}


@st.cache_data(show_spinner="Scoring features...")
def feature_analysis(source_key, _data):
    sample = sample_groups(_data, 20000)
    dev, _ = split_holdout(sample, "sentiment")
    x = dev[ALL_FEATURES].astype(float)
    mi = pd.Series(mutual_info_classif(x, dev["sentiment"], random_state=RANDOM_STATE),
                   index=ALL_FEATURES).sort_values(ascending=False)
    corr = x.corr()
    remaining, pairs = set(ALL_FEATURES), []
    for i, left in enumerate(ALL_FEATURES):
        for right in ALL_FEATURES[i + 1:]:
            value = corr.loc[left, right]
            if abs(value) > 0.85:
                pairs.append({"Feature A": left, "Feature B": right, "Correlation": round(value, 3)})
                if left in remaining and right in remaining:
                    remaining.remove(right if mi[left] >= mi[right] else left)
    return mi, corr, pd.DataFrame(pairs), [c for c in ALL_FEATURES if c in remaining]


# ---------------------------------------------------------------- page helpers
def show_figure(fig):
    st.pyplot(fig, width="content")
    plt.close(fig)


def confusion_figure(y, pred, names):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y, pred, labels=range(len(names))), annot=True, fmt="d",
                cmap="Blues", xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def report_frame(y, pred, names):
    report = classification_report(y, pred, labels=range(len(names)), target_names=names,
                                   output_dict=True, zero_division=0)
    return pd.DataFrame({k: v for k, v in report.items() if isinstance(v, dict)}).T.round(3)


def main():
    st.set_page_config(page_title="Review Analyzer", layout="wide")
    st.title("Trust-Adjusted Review Analyzer")

    with st.sidebar:
        st.header("Data")
        path = st.text_input("CSV path on this machine", "public_reviews_dataset_cleaned.csv")
        upload = st.file_uploader("...or upload a CSV", type="csv")
        st.header("Training")
        choice = st.select_slider("Rows to train on", ["10,000", "25,000", "50,000", "100,000", "All"], "25,000")
        max_rows = None if choice == "All" else int(choice.replace(",", ""))
        folds = st.slider("Cross-validation folds", 3, 5, 3)
        st.caption("Use All rows and 5 folds for the numbers you report. It takes much longer.")

    if upload is not None:
        source, key = upload, f"upload:{upload.name}:{upload.size}:{upload.file_id}"
    elif Path(path).is_file():
        info = Path(path).stat()
        source, key = path, f"path:{Path(path).resolve()}:{info.st_size}:{info.st_mtime}"
    else:
        st.info("Enter the path to your CSV in the sidebar, or upload it. Both "
                "`public_reviews_dataset_cleaned.csv` and `reviews_full_merged.csv` work.")
        return

    raw, repaired = load_csv(key, source)
    cols = find_columns(raw)
    if not cols["text"] or not cols["rating"]:
        st.error("The CSV needs `review_text` and a rating column (`review_rating` or `star_rating`).")
        return
    if repaired:
        st.warning("The CSV was malformed, so it was read row by row. Bad rows were padded or truncated.")
    data, steps = clean_reviews(key, raw)
    if len(data) < 200 or data["sentiment"].nunique() < 3:
        st.error("Need at least 200 clean reviews covering negative, neutral and positive ratings.")
        return

    tabs = st.tabs(["Overview", "Cleaning", "Features", "Sentiment", "Fake-review risk", "Try a review"])

    with tabs[0]:
        missing, duplicates, length_stats, words, numeric, text_summary = profile(key, raw)
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{len(raw):,}")
        b.metric("Columns", raw.shape[1])
        c.metric("Duplicate rows", f"{duplicates:,}")
        d.metric("Clean rows", f"{len(data):,}")
        left, right = st.columns(2)
        left.subheader("Ratings")
        left.bar_chart(data["rating"].value_counts().sort_index())
        right.subheader("Sentiment")
        right.bar_chart(data["sentiment"].map(dict(enumerate(SENTIMENT_NAMES))).value_counts())
        if "is_fake" in data:
            left.subheader("Fake label")
            left.bar_chart(data["is_fake"].map(dict(enumerate(FAKE_NAMES))).value_counts())
        right.subheader("Words per review (up to 95th percentile)")
        counts, edges = np.histogram(words[words <= words.quantile(0.95)], bins=40)
        right.bar_chart(pd.DataFrame({"reviews": counts}, index=edges[:-1].round().astype(int)))
        left, right = st.columns(2)
        left.subheader("Missing values")
        left.dataframe(missing)
        right.subheader("Review length")
        right.dataframe(length_stats)
        st.subheader("Numeric summary")
        st.dataframe(numeric)
        st.subheader("Text and category summary")
        st.dataframe(text_summary)
        st.subheader("Sample rows")
        st.dataframe(raw.head(20))

    with tabs[1]:
        st.subheader("Rows left after each cleaning step")
        st.dataframe(steps, hide_index=True)
        st.dataframe(data[["full_review_text", "text_tfidf", "rating"]].head(20))

    with tabs[2]:
        mi, corr, pairs, selected = feature_analysis(key, data)
        st.caption("Computed on the development split of a sample of up to about 20,000 reviews.")
        left, right = st.columns(2)
        left.subheader("Mutual information with sentiment")
        left.bar_chart(mi, horizontal=True)
        with right:
            st.subheader("Correlation")
            fig, ax = plt.subplots(figsize=(7, 5.5))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
            fig.tight_layout()
            show_figure(fig)
        st.write("**Kept after removing pairs with |r| > 0.85:**", ", ".join(selected))
        if not pairs.empty:
            st.dataframe(pairs, hide_index=True)

    signature = (key, max_rows, folds)

    with tabs[3]:
        st.write("Three classes from star rating: Logistic Regression vs Naive Bayes, "
                 "with reviewer-grouped cross-validation and a 20% holdout.")
        tune = st.checkbox("Tune settings (slower)")
        if st.button("Train sentiment model", type="primary"):
            bar = st.progress(0.0)
            try:
                result = train_sentiment(data, max_rows, folds, tune, bar)
                st.session_state["sentiment"] = {**result, "signature": signature}
            except ValueError as error:
                st.error(f"Training failed: {error}")
            bar.empty()
        result = st.session_state.get("sentiment")
        if result and result["signature"] == signature:
            y, pred, best = result["y"], result["pred"], result["best"]
            st.success(f"Chosen on validation: {best['model']} "
                       f"(param {best['param']}, weight power {best['weight_power']}, "
                       f"{best['vocab']} terms, {best['features']})")
            st.caption(f"Development {result['dev_rows']:,} rows, holdout {result['hold_rows']:,} rows")
            a, b, c, d = st.columns(4)
            a.metric("Holdout accuracy", f"{accuracy_score(y, pred):.3f}")
            b.metric("Macro F1", f"{f1_score(y, pred, average='macro'):.3f}")
            c.metric("Neutral F1", f"{f1_score(y, pred, labels=[1], average='macro'):.3f}")
            d.metric("Always-majority accuracy", f"{np.bincount(y).max() / len(y):.3f}")
            st.subheader("Cross-validation")
            st.dataframe(result["table"].sort_values("Accuracy", ascending=False).round(4), hide_index=True)
            left, right = st.columns(2)
            with left:
                show_figure(confusion_figure(y, pred, SENTIMENT_NAMES))
            right.dataframe(report_frame(y, pred, SENTIMENT_NAMES))

    with tabs[4]:
        if "is_fake" not in data or data["is_fake"].nunique() < 2:
            st.info("This file has no usable fake / real label.")
        else:
            st.write("Logistic Regression, LightGBM, Random Forest and weighted hybrids. "
                     "The winner and threshold are chosen on validation only.")
            st.caption(f"The label comes from `{cols['fake']}`. Treat it as a proxy, not proof that "
                       "a review is fake.")
            if LGBMClassifier is None:
                st.warning("LightGBM is not installed, so it is left out. Run `pip install lightgbm`.")
            fraction = st.slider("Share of development data used for cross-validation", 0.2, 1.0, 0.35, 0.05)
            if st.button("Train fake-risk models", type="primary"):
                bar = st.progress(0.0)
                try:
                    result = train_fake(data, max_rows, folds, fraction, bar)
                    st.session_state["fake"] = {**result, "signature": signature}
                except ValueError as error:
                    st.error(f"Training failed: {error}")
                bar.empty()
            result = st.session_state.get("fake")
            if result and result["signature"] == signature:
                st.success(f"Chosen on validation: {result['winner']} at threshold {result['threshold']}")
                st.caption(f"Development {result['dev_rows']:,}, cross-validation {result['cv_rows']:,}, "
                           f"holdout {result['hold_rows']:,} rows")
                for column, (name, value) in zip(st.columns(5), result["metrics"].items()):
                    column.metric(f"Holdout {name}", f"{value:.3f}")
                st.subheader("Out-of-fold validation")
                st.dataframe(result["table"].round(4), hide_index=True)
                st.subheader("Overfitting check (train vs validation)")
                st.dataframe(result["overfit"].round(4))
                left, right = st.columns(2)
                with left:
                    show_figure(confusion_figure(result["y"], result["pred"], FAKE_NAMES))
                right.dataframe(report_frame(result["y"], result["pred"], FAKE_NAMES))

    with tabs[5]:
        sentiment = st.session_state.get("sentiment")
        fake = st.session_state.get("fake")
        sentiment = sentiment if sentiment and sentiment["signature"] == signature else None
        fake = fake if fake and fake["signature"] == signature else None
        if not sentiment and not fake:
            st.info("Train a model in the Sentiment or Fake-review risk tab first.")
        else:
            title = st.text_input("Review title")
            body = st.text_area("Review text")
            if st.button("Analyze") and body.strip():
                full = f"{title.strip()} {body.strip()}".strip()
                row = add_features(pd.DataFrame({"full_review_text": [full]}))
                row["text_tfidf"] = tfidf_clean(light_clean(full))
                if sentiment:
                    p = sentiment["model"].predict_proba(transform(sentiment["stages"], row))[0]
                    st.subheader(f"Sentiment: {SENTIMENT_NAMES[int(p.argmax())]}")
                    st.bar_chart(pd.Series(p, index=SENTIMENT_NAMES), horizontal=True)
                if fake:
                    x = transform(fake["stages"], row)
                    risk = sum(w * fake["models"][k].predict_proba(x)[0, 1] for k, w in fake["weights"].items())
                    flag = "Flagged as likely fake" if risk >= fake["threshold"] else "Not flagged"
                    st.subheader(f"Fake-risk score: {risk:.2f} ({flag})")
                    st.progress(float(np.clip(risk, 0, 1)))
            if st.button("Save trained models to the models folder"):
                Path("models").mkdir(exist_ok=True)
                for name, result in (("sentiment", sentiment), ("fake_risk", fake)):
                    if result:
                        keep = {k: result[k] for k in ("model", "models", "stages", "weights", "threshold", "best")
                                if k in result}
                        joblib.dump(keep, f"models/{name}.joblib")
                st.success("Saved.")


if __name__ == "__main__":
    main()
