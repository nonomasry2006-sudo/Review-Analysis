"""Customer review analyzer: sentiment and fake-review risk (Streamlit).

Supports switching between:
1. Pandas + scikit-learn / LightGBM pipeline
2. PySpark + Spark MLlib pipeline
"""

import csv
import html
import io
import re
import tempfile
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from lightgbm import LGBMClassifier
except (ImportError, OSError):
    LGBMClassifier = None

try:
    from pyspark.ml.classification import (
        GBTClassifier as SparkGBTClassifier,
        LogisticRegression as SparkLogisticRegression,
        NaiveBayes as SparkNaiveBayes,
        RandomForestClassifier as SparkRandomForestClassifier,
    )
    from pyspark.ml.feature import (
        CountVectorizer as SparkCountVectorizer,
        IDF as SparkIDF,
        MinMaxScaler as SparkMinMaxScaler,
        NGram as SparkNGram,
        StandardScaler as SparkStandardScaler,
        Tokenizer as SparkTokenizer,
        VectorAssembler as SparkVectorAssembler,
        VectorSlicer as SparkVectorSlicer,
    )
    from pyspark.ml.functions import array_to_vector, vector_to_array
    from pyspark.ml.stat import Correlation as SparkCorrelation
    from pyspark.sql import SparkSession, Window, functions as F

    PYSPARK_AVAILABLE = True
    PYSPARK_IMPORT_ERROR = ""
except Exception as exc:
    PYSPARK_AVAILABLE = False
    PYSPARK_IMPORT_ERROR = str(exc)


HOLDOUT_SEED = 100
RANDOM_STATE = 42
MAX_F1_DROP = 0.01
MAX_CLOUD_ROWS = 100000
TREE_TEXT_FEATURES = 1000

BASE_FEATURES = ["word_count", "char_length", "exclamation_count", "caps_ratio", "question_count"]
ALL_FEATURES = BASE_FEATURES + [
    "digit_count",
    "caps_word_count",
    "avg_word_len",
    "unique_word_ratio",
    "hype_word_count",
    "exclam_per_word",
]
FEATURE_SETS = {"5 features": BASE_FEATURES, "11 features": ALL_FEATURES}
HYPE_WORDS = [
    "amazing",
    "awesome",
    "excellent",
    "perfect",
    "incredible",
    "fantastic",
    "love",
    "best",
    "wonderful",
    "terrible",
    "horrible",
    "worst",
    "awful",
    "disappointing",
]
HYPE_WORDS_SET = set(HYPE_WORDS)
SENTIMENT_NAMES = ["Negative", "Neutral", "Positive"]
FAKE_NAMES = ["Real", "Fake"]
FAKE_MAP = {
    **dict.fromkeys(["cg", "fake", "spam", "1", "1.0", "true", "yes"], 1),
    **dict.fromkeys(["or", "real", "genuine", "0", "0.0", "false", "no"], 0),
}
COLUMN_ALIASES = {
    "text": ["review_text"],
    "title": ["review_title"],
    "rating": ["review_rating", "star_rating"],
    "user": ["reviewer_id", "user_id"],
    "fake": ["reviewer_classified_fake", "is_fake_review"],
}
NEEDED_COLS = {c for names in COLUMN_ALIASES.values() for c in names}
CONFIG_KEYS = ["model", "param", "weight_power", "vocab", "min_df", "features"]


# ---------------------------------------------------------------- Spark session
@st.cache_resource(show_spinner="Starting local Spark session...")
def get_spark():
    if not PYSPARK_AVAILABLE:
        raise RuntimeError(f"PySpark is not installed or Java is missing: {PYSPARK_IMPORT_ERROR}")
    spark = (
        SparkSession.builder.master("local[*]")
        .appName("TrustAdjustedReviewAnalyzer")
        .config("spark.driver.memory", "256m")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ---------------------------------------------------------------- shared helpers
def find_columns_from_list(columns):
    col_set = set(columns)
    return {role: next((c for c in names if c in col_set), None) for role, names in COLUMN_ALIASES.items()}


def light_clean(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tfidf_clean(text):
    text = re.sub("[\u2018\u2019]", "'", text.lower())
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def add_features_pd(frame):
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
    out["hype_word_count"] = lower.map(lambda t: sum(w in HYPE_WORDS_SET for w in t))
    out["exclam_per_word"] = out["exclamation_count"] / out["word_count"].clip(lower=1)
    return out


def show_figure(fig):
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def confusion_figure(y, pred, names):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        confusion_matrix(y, pred, labels=range(len(names))),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def report_frame(y, pred, names):
    report = classification_report(
        y, pred, labels=range(len(names)), target_names=names, output_dict=True, zero_division=0
    )
    return pd.DataFrame({k: v for k, v in report.items() if isinstance(v, dict)}).T.round(3)


def binary_scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, p),
    }


def build_diverse_sample_pool(df_pool, per_bucket=60):
    """Build a balanced pool across sentiment and authenticity buckets so good & bad reviews both appear."""
    if df_pool.empty:
        return df_pool
    out = df_pool.copy()
    out["Sentiment"] = out["sentiment"].map(dict(enumerate(SENTIMENT_NAMES)))
    if "is_fake" in out.columns:
        out["Authenticity"] = out["is_fake"].map(dict(enumerate(FAKE_NAMES)))
        group_cols = ["Sentiment", "Authenticity"]
    else:
        group_cols = ["Sentiment"]

    rng = np.random.default_rng(RANDOM_STATE)
    chunks = []
    for _, grp in out.groupby(group_cols, sort=True):
        take = min(len(grp), per_bucket)
        idx = rng.choice(grp.index.to_numpy(), size=take, replace=False)
        chunks.append(grp.loc[idx])
    combined = pd.concat(chunks).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    return combined


# ==============================================================================
# 1. PANDAS + SCIKIT-LEARN ENGINE
# ==============================================================================
def read_tolerant_pd(handle):
    csv.field_size_limit(10_000_000)
    reader = csv.reader(handle, skipinitialspace=True)
    headers = next(reader)
    n = len(headers)
    rows = []
    for i, row in enumerate(reader):
        if i >= MAX_CLOUD_ROWS:
            break
        rows.append((row + [None] * n)[:n])
    df = pd.DataFrame(rows, columns=headers).replace("", np.nan)
    keep = [c for c in df.columns if c in NEEDED_COLS]
    return df[keep] if keep else df


@st.cache_resource(show_spinner="[Pandas] Loading CSV...", max_entries=1)
def load_csv_pd(source_key, _source):
    try:
        df = pd.read_csv(
            _source,
            usecols=lambda c: c in NEEDED_COLS,
            nrows=MAX_CLOUD_ROWS,
            low_memory=False,
        )
        return df, False
    except (pd.errors.ParserError, UnicodeDecodeError):
        if isinstance(_source, (str, Path)):
            with open(_source, encoding="utf-8", errors="replace", newline="") as f:
                return read_tolerant_pd(f), True
        _source.seek(0)
        text = _source.getvalue().decode("utf-8", errors="replace")
        return read_tolerant_pd(io.StringIO(text)), True


@st.cache_data(show_spinner="[Pandas] Profiling data...", max_entries=1)
def profile_pd(source_key, _df):
    missing = _df.isna().sum()
    missing = pd.DataFrame({"Missing": missing, "Percent": (missing / len(_df) * 100).round(2)})
    text = _df["review_text"].dropna().astype(str)
    lengths = pd.DataFrame({"characters": text.str.len(), "words": text.str.split().str.len()})
    return (
        missing[missing["Missing"] > 0].sort_values("Missing", ascending=False),
        int(_df.duplicated().sum()),
        lengths.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1),
        lengths["words"],
        _df.describe().T.round(2),
        _df.describe(exclude="number").T.astype(str),
    )


@st.cache_resource(show_spinner="[Pandas] Cleaning reviews and building features...", max_entries=1)
def clean_reviews_pd(source_key, _df):
    cols = find_columns_from_list(_df.columns)
    steps = [("Raw rows (capped)", len(_df))]

    df = _df.dropna(subset=[cols["text"]])
    text = df[cols["text"]].astype(str).str.strip()
    df, text = df[text != ""], text[text != ""]
    title = (
        df[cols["title"]].fillna("").astype(str).str.strip()
        if cols["title"]
        else pd.Series("", index=df.index)
    )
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
    return add_features_pd(out), pd.DataFrame(steps, columns=["Step", "Rows"])


@st.cache_data(show_spinner="[Pandas] Preparing diverse sample reviews...", max_entries=1)
def sample_pool_pd(source_key, _data_pd):
    keep = ["full_review_text", "rating", "sentiment", "word_count", "caps_ratio", "exclamation_count", "hype_word_count"]
    if "is_fake" in _data_pd.columns:
        keep.append("is_fake")
    return build_diverse_sample_pool(_data_pd[keep], per_bucket=80)


def sample_groups_pd(df, max_rows):
    if max_rows is None or len(df) <= max_rows:
        return df
    groups = df["group"].unique()
    rng = np.random.default_rng(RANDOM_STATE)
    keep = rng.choice(groups, size=max(1, int(len(groups) * max_rows / len(df))), replace=False)
    return df[df["group"].isin(set(keep))].reset_index(drop=True)


def split_holdout_pd(df, target):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=HOLDOUT_SEED)
    dev_idx, hold_idx = next(splitter.split(df, df[target], groups=df["group"]))
    return df.iloc[dev_idx].reset_index(drop=True), df.iloc[hold_idx].reset_index(drop=True)


def clip_pd(scaler, values):
    return np.clip(values, 0, 1) if isinstance(scaler, MinMaxScaler) else values


def transform_pd(stages, frame):
    vec, scaler, num_cols = stages
    numbers = clip_pd(scaler, scaler.transform(frame[num_cols].astype(float)))
    return hstack([vec.transform(frame["text_tfidf"]), csr_matrix(numbers)]).tocsr()


def build_matrices_pd(train, test, num_cols, vocab, min_df, scaler_kind, max_df=1.0):
    vec = TfidfVectorizer(
        max_features=vocab, ngram_range=(1, 2), min_df=min_df, max_df=max_df, sublinear_tf=True, dtype=np.float32
    )
    x_train_text = vec.fit_transform(train["text_tfidf"])
    scaler = MinMaxScaler() if scaler_kind == "minmax" else StandardScaler()
    x_train_num = scaler.fit_transform(train[num_cols].astype(float))
    stages = (vec, scaler, num_cols)
    x_train = hstack([x_train_text, csr_matrix(clip_pd(scaler, x_train_num))]).tocsr()
    return x_train, transform_pd(stages, test), stages


def fit_sentiment_pd(cfg, x, y):
    counts = np.bincount(y, minlength=3)
    weights = (len(y) / (3 * np.maximum(counts, 1))) ** cfg["weight_power"]
    if cfg["model"] == "Logistic Regression":
        model = LogisticRegression(C=cfg["param"], max_iter=300, random_state=RANDOM_STATE)
    else:
        model = MultinomialNB(alpha=cfg["param"])
    return model.fit(x, y, sample_weight=weights[y])


def cv_sentiment_pd(dev, configs, folds, progress, label):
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
            progress.progress(done / total, text=f"[Pandas] {label}: fit {done + 1} of {total}")
            x_tr, x_va, _ = build_matrices_pd(
                dev.iloc[tr], dev.iloc[va], FEATURE_SETS[features], vocab, min_df, "minmax"
            )
            for i in members:
                model = fit_sentiment_pd(configs[i], x_tr, y[tr])
                probs[i][np.ix_(va, model.classes_)] = model.predict_proba(x_va)
            done += 1

    rows = []
    for cfg, p in zip(configs, probs):
        pred = p.argmax(axis=1)
        rows.append(
            {
                **cfg,
                "Accuracy": accuracy_score(y, pred),
                "Macro_F1": f1_score(y, pred, average="macro"),
                "Neutral_F1": f1_score(y, pred, labels=[1], average="macro"),
                "ROC_AUC": roc_auc_score(y, p, multi_class="ovr"),
            }
        )
    return pd.DataFrame(rows)


def train_sentiment_pd(data, max_rows, folds, tune, progress):
    df = sample_groups_pd(data, max_rows)
    dev, hold = split_holdout_pd(df, "sentiment")
    lr = {
        "model": "Logistic Regression",
        "param": 1.0,
        "weight_power": 1.0,
        "vocab": 15000,
        "min_df": 5,
        "features": "5 features",
    }
    nb = {**lr, "model": "Naive Bayes", "param": 0.5, "weight_power": 0.0}

    configs = [lr, nb]
    if tune:
        configs += [
            {**lr, "param": c, "weight_power": w}
            for c in (1.0, 0.1)
            for w in (0.5, 1.0)
            if not (c == 1.0 and w == 1.0)
        ]
        configs += [
            {**nb, "param": a, "weight_power": w}
            for a in (0.5, 1.0)
            for w in (0.0, 0.5)
            if not (a == 0.5 and w == 0.0)
        ]
    table = cv_sentiment_pd(dev, configs, folds, progress, "Comparing models")

    baseline = table.iloc[:2].sort_values("Macro_F1", ascending=False).iloc[0]
    floor = baseline["Macro_F1"] - MAX_F1_DROP

    def pick(t):
        return t[t["Macro_F1"] >= floor].sort_values(["Accuracy", "Macro_F1"], ascending=False).iloc[0]

    if tune:
        first = {k: pick(table)[k] for k in CONFIG_KEYS}
        step2 = [
            {**first, "vocab": v, "min_df": m, "features": f}
            for v, m in ((15000, 5), (30000, 3))
            for f in FEATURE_SETS
        ]
        table = pd.concat([table, cv_sentiment_pd(dev, step2, folds, progress, "Tuning features")])
        table = table.drop_duplicates(subset=CONFIG_KEYS).reset_index(drop=True)
        best = {k: pick(table)[k] for k in CONFIG_KEYS}
    else:
        best = {k: baseline[k] for k in CONFIG_KEYS}

    progress.progress(1.0, text="[Pandas] Training final model on holdout...")
    x_dev, x_hold, stages = build_matrices_pd(
        dev, hold, FEATURE_SETS[best["features"]], int(best["vocab"]), int(best["min_df"]), "minmax"
    )
    model = fit_sentiment_pd(best, x_dev, dev["sentiment"].to_numpy())
    return {
        "engine": "pandas",
        "table": table,
        "best": best,
        "model": model,
        "stages": stages,
        "y": hold["sentiment"].to_numpy(),
        "pred": model.predict(x_hold),
        "dev_rows": len(dev),
        "hold_rows": len(hold),
    }


def make_fake_models_pd(seed, final=False):
    models = {"lr": LogisticRegression(max_iter=350 if final else 250, class_weight="balanced", random_state=seed)}
    if LGBMClassifier is not None:
        models["lgbm"] = LGBMClassifier(
            n_estimators=100 if final else 70,
            learning_rate=0.12,
            num_leaves=31,
            max_bin=63,
            colsample_bytree=0.15,
            subsample=0.8,
            subsample_freq=1,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    models["rf"] = RandomForestClassifier(
        n_estimators=70 if final else 50,
        max_depth=24 if final else 20,
        max_features="sqrt",
        max_samples=0.25,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    return models


PD_FAKE_LABELS = {"lr": "Logistic Regression", "lgbm": "LightGBM", "rf": "Random Forest"}


def train_fake_pd(data, max_rows, folds, cv_fraction, progress):
    df = sample_groups_pd(data, max_rows)
    dev, hold = split_holdout_pd(df, "is_fake")
    cv_df = sample_groups_pd(dev, int(len(dev) * cv_fraction))
    y = cv_df["is_fake"].to_numpy()

    oof = {k: np.zeros(len(cv_df)) for k in make_fake_models_pd(0)}
    records = []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr, va) in enumerate(splitter.split(cv_df, y, groups=cv_df["group"]), 1):
        x_tr, x_va, _ = build_matrices_pd(cv_df.iloc[tr], cv_df.iloc[va], ALL_FEATURES, 12000, 5, "standard", max_df=0.90)
        for key, model in make_fake_models_pd(RANDOM_STATE + fold).items():
            progress.progress((fold - 1) / (folds + 1), text=f"[Pandas] Fold {fold}/{folds}: {PD_FAKE_LABELS[key]}")
            model.fit(x_tr, y[tr])
            p_tr, p_va = model.predict_proba(x_tr)[:, 1], model.predict_proba(x_va)[:, 1]
            oof[key][va] = p_va
            records.append(
                {
                    "Model": PD_FAKE_LABELS[key],
                    "Train_F1": f1_score(y[tr], p_tr >= 0.5),
                    "Val_F1": f1_score(y[va], p_va >= 0.5),
                    "Train_AUC": roc_auc_score(y[tr], p_tr),
                    "Val_AUC": roc_auc_score(y[va], p_va),
                }
            )

    overfit = pd.DataFrame(records).groupby("Model").mean()
    overfit["F1_gap"] = overfit["Train_F1"] - overfit["Val_F1"]
    overfit["AUC_gap"] = overfit["Train_AUC"] - overfit["Val_AUC"]

    candidates = {PD_FAKE_LABELS[k]: {k: 1.0} for k in oof}
    for tree in [k for k in oof if k != "lr"]:
        for w in (0.3, 0.5, 0.7):
            name = f"Hybrid LR+{PD_FAKE_LABELS[tree]} ({w} / {round(1 - w, 1)})"
            candidates[name] = {"lr": w, tree: 1 - w}

    def blend(weights, probs):
        return sum(w * probs[k] for k, w in weights.items())

    table = pd.DataFrame([{"Candidate": n, **binary_scores(y, blend(w, oof))} for n, w in candidates.items()])
    table = table.sort_values(["ROC_AUC", "F1"], ascending=False).reset_index(drop=True)
    winner = table.loc[0, "Candidate"]
    weights = candidates[winner]
    oof_winner = blend(weights, oof)
    threshold = max(np.arange(0.35, 0.71, 0.05).round(2), key=lambda t: f1_score(y, oof_winner >= t))

    progress.progress(folds / (folds + 1), text="[Pandas] Training winner and testing on holdout...")
    x_dev, x_hold, stages = build_matrices_pd(dev, hold, ALL_FEATURES, 20000, 5, "standard", max_df=0.90)
    models = {k: m.fit(x_dev, dev["is_fake"]) for k, m in make_fake_models_pd(RANDOM_STATE, final=True).items() if k in weights}
    p_hold = blend(weights, {k: m.predict_proba(x_hold)[:, 1] for k, m in models.items()})
    y_hold = hold["is_fake"].to_numpy()
    progress.progress(1.0, text="Done")
    return {
        "engine": "pandas",
        "table": table,
        "overfit": overfit,
        "winner": winner,
        "weights": weights,
        "threshold": float(threshold),
        "models": models,
        "stages": stages,
        "y": y_hold,
        "p": p_hold,
        "pred": (p_hold >= threshold).astype(int),
        "metrics": binary_scores(y_hold, p_hold, threshold),
        "dev_rows": len(dev),
        "hold_rows": len(hold),
        "cv_rows": len(cv_df),
    }


@st.cache_data(show_spinner="[Pandas] Scoring features...", max_entries=1)
def feature_analysis_pd(source_key, _data):
    sample = sample_groups_pd(_data, 20000)
    dev, _ = split_holdout_pd(sample, "sentiment")
    x = dev[ALL_FEATURES].astype(float)
    mi = pd.Series(
        mutual_info_classif(x, dev["sentiment"], random_state=RANDOM_STATE), index=ALL_FEATURES
    ).sort_values(ascending=False)
    corr = x.corr()
    remaining, pairs = set(ALL_FEATURES), []
    for i, left in enumerate(ALL_FEATURES):
        for right in ALL_FEATURES[i + 1 :]:
            value = corr.loc[left, right]
            if abs(value) > 0.85:
                pairs.append({"Feature A": left, "Feature B": right, "Correlation": round(value, 3)})
                if left in remaining and right in remaining:
                    remaining.remove(right if mi[left] >= mi[right] else left)
    return mi, corr, pd.DataFrame(pairs), [c for c in ALL_FEATURES if c in remaining]


# ==============================================================================
# 2. PYSPARK + SPARK MLLIB ENGINE
# ==============================================================================
def strip_sp(c):
    return F.regexp_replace(c, r"(?U)^\s+|\s+$", "")


def word_count_sp(c):
    s = strip_sp(c)
    return F.when(s == "", 0).otherwise(F.size(F.split(s, r"(?U)\s+")))


@st.cache_resource(show_spinner="[PySpark] Loading CSV into Spark DataFrame...", max_entries=1)
def load_csv_spark(source_key, _source):
    spark = get_spark()
    if isinstance(_source, (str, Path)):
        filepath = str(Path(_source).resolve())
    else:
        _source.seek(0)
        tmp_dir = Path(tempfile.gettempdir()) / "streamlit_spark_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", _source.name)
        tmp_file = tmp_dir / safe_name
        tmp_file.write_bytes(_source.getvalue())
        filepath = str(tmp_file)

    raw = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(filepath)
    )
    keep = [c for c in raw.columns if c in NEEDED_COLS]
    if keep:
        raw = raw.select(*keep)
    raw = raw.limit(MAX_CLOUD_ROWS).cache()
    raw.count()
    return raw


@st.cache_data(show_spinner="[PySpark] Profiling Spark DataFrame...", max_entries=1)
def profile_spark(source_key, _sdf):
    total = _sdf.count()
    exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in _sdf.columns]
    counts = _sdf.agg(*exprs).first().asDict()
    miss_rows = [
        {"Column": c, "Missing": int(n), "Percent": round(n / max(total, 1) * 100, 2)}
        for c, n in counts.items()
        if n > 0
    ]
    missing_df = (
        pd.DataFrame(miss_rows).sort_values("Missing", ascending=False).set_index("Column")
        if miss_rows
        else pd.DataFrame(columns=["Missing", "Percent"])
    )

    duplicates = int(total - _sdf.dropDuplicates().count())

    txt = F.coalesce(F.col("review_text").cast("string"), F.lit(""))
    length_sdf = _sdf.filter(F.col("review_text").isNotNull()).select(
        F.length(txt).alias("characters"), word_count_sp(txt).alias("words")
    )
    length_pd = length_sdf.toPandas()
    length_stats = length_pd.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1)

    cols = find_columns_from_list(_sdf.columns)
    num_cols = [cols["rating"]] if cols["rating"] else []
    if num_cols:
        num_sdf = _sdf.select(F.col(num_cols[0]).cast("double").alias(num_cols[0]))
        numeric_pd = (
            num_sdf.summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max")
            .toPandas()
            .set_index("summary")
        )
    else:
        numeric_pd = pd.DataFrame()

    text_rows = []
    for c in _sdf.columns:
        if c == cols["rating"]:
            continue
        col = F.col(c)
        cnt, uniq = _sdf.agg(F.count(col), F.countDistinct(col)).first()
        top = _sdf.filter(col.isNotNull()).groupBy(c).count().orderBy(F.desc("count")).first()
        text_rows.append(
            {
                "Column": c,
                "count": int(cnt),
                "unique": int(uniq),
                "top": None if top is None else str(top[0])[:60],
                "freq": None if top is None else int(top[1]),
            }
        )
    text_summary_pd = pd.DataFrame(text_rows).set_index("Column") if text_rows else pd.DataFrame()

    return missing_df, duplicates, length_stats, length_pd["words"], numeric_pd, text_summary_pd


@st.cache_resource(show_spinner="[PySpark] Cleaning reviews & engineering features in Spark...", max_entries=1)
def clean_reviews_spark(source_key, _sdf):
    cols = find_columns_from_list(_sdf.columns)
    raw_count = _sdf.count()
    steps = [("Raw rows (capped)", raw_count)]

    cleaned = _sdf.dropna(subset=[cols["text"]])
    cleaned = cleaned.withColumn(cols["text"], strip_sp(F.col(cols["text"]).cast("string")))
    cleaned = cleaned.filter(F.col(cols["text"]) != "")

    if cols["title"]:
        title = strip_sp(F.coalesce(F.col(cols["title"]).cast("string"), F.lit("")))
        cleaned = cleaned.withColumn("full_review_text", strip_sp(F.concat(title, F.lit(" "), F.col(cols["text"]))))
    else:
        cleaned = cleaned.withColumn("full_review_text", F.col(cols["text"]))

    cleaned = cleaned.withColumn("_row_idx", F.monotonically_increasing_id())
    if cols["user"]:
        cleaned = cleaned.withColumn(
            "group",
            F.coalesce(F.col(cols["user"]).cast("string"), F.concat(F.lit("row_"), F.col("_row_idx").cast("string"))),
        )
    else:
        cleaned = cleaned.withColumn("group", F.concat(F.lit("row_"), F.col("_row_idx").cast("string")))

    full = F.col("full_review_text")
    cleaned = (
        cleaned.withColumn("char_length", F.length(full))
        .withColumn("word_count", word_count_sp(full))
        .withColumn("exclamation_count", F.length(full) - F.length(F.regexp_replace(full, "!", "")))
        .withColumn("question_count", F.length(full) - F.length(F.regexp_replace(full, r"\?", "")))
        .withColumn(
            "caps_ratio",
            F.length(F.regexp_replace(full, r"[^\p{Lu}]", "")) / F.greatest(F.length(full), F.lit(1)),
        )
    )
    cleaned = cleaned.filter(F.col("word_count") >= 2)

    t = F.regexp_replace(full, r"<[^>]+>", " ")
    t = F.regexp_replace(t, r"(?U)http\S+|www\.\S+", " ")
    t = strip_sp(F.regexp_replace(t, r"(?U)\s+", " "))
    d = F.lower(t)
    d = F.regexp_replace(d, "[\u2018\u2019]", "'")
    d = F.regexp_replace(d, r"(?U)[^a-z0-9\s']", " ")
    d = strip_sp(F.regexp_replace(d, r"(?U)\s+", " "))
    cleaned = cleaned.withColumn("text_tfidf", d).filter(F.col("text_tfidf") != "")

    cleaned = cleaned.withColumn("rating", F.col(cols["rating"]).cast("double"))
    cleaned = cleaned.dropna(subset=["rating"]).filter(F.col("rating").between(1, 5))
    r = F.col("rating")
    cleaned = cleaned.withColumn(
        "sentiment", F.when(r <= 2, 0).when(r == 3, 1).when(r >= 4, 2).otherwise(-1)
    ).filter(F.col("sentiment") != -1)

    has_fake = False
    if cols["fake"]:
        fake_ones = ["cg", "fake", "spam", "1", "1.0", "true", "yes"]
        fake_zeros = ["or", "real", "genuine", "0", "0.0", "false", "no"]
        f = F.lower(strip_sp(F.col(cols["fake"]).cast("string")))
        cleaned = cleaned.withColumn(
            "is_fake", F.when(f.isin(fake_ones), 1).when(f.isin(fake_zeros), 0)
        ).dropna(subset=["is_fake"])
        cleaned = cleaned.withColumn("is_fake", F.col("is_fake").cast("int"))

        w = Window.partitionBy("text_tfidf")
        cleaned = cleaned.withColumn("_fmin", F.min("is_fake").over(w)).withColumn("_fmax", F.max("is_fake").over(w))
        cleaned = cleaned.filter(F.col("_fmin") == F.col("_fmax")).drop("_fmin", "_fmax")
        has_fake = True

    cleaned = cleaned.dropDuplicates(["text_tfidf"])

    raw = F.coalesce(F.col("full_review_text"), F.lit(""))
    words = F.regexp_extract_all(raw, F.lit(r"(?U)\b[\w']+\b"), 0)
    lower_words = F.transform(words, lambda w: F.lower(w))
    cleaned = (
        cleaned.withColumn("digit_count", F.length(raw) - F.length(F.regexp_replace(raw, r"(?U)\d", "")))
        .withColumn("caps_word_count", F.size(F.regexp_extract_all(raw, F.lit(r"(?U)\b[A-Z]{2,}\b"), 0)))
        .withColumn(
            "avg_word_len",
            F.when(F.size(words) == 0, F.lit(0.0)).otherwise(
                F.aggregate(F.transform(words, lambda w: F.length(w).cast("double")), F.lit(0.0), lambda a, x: a + x)
                / F.size(words)
            ),
        )
        .withColumn("unique_word_ratio", F.size(F.array_distinct(lower_words)) / F.greatest(F.size(lower_words), F.lit(1)))
        .withColumn("hype_word_count", F.size(F.filter(lower_words, lambda w: w.isin(*HYPE_WORDS))))
        .withColumn("exclam_per_word", F.col("exclamation_count") / F.greatest(F.col("word_count"), F.lit(1)))
    )

    keep_cols = ["group", "full_review_text", "text_tfidf", "rating", "sentiment"] + ALL_FEATURES
    if has_fake:
        keep_cols.append("is_fake")
    cleaned = cleaned.select(*keep_cols).cache()
    final_count = cleaned.count()
    steps.append(("Cleaned, conflict-free & deduplicated", final_count))
    return cleaned, pd.DataFrame(steps, columns=["Step", "Rows"])


@st.cache_data(show_spinner="[PySpark] Preparing diverse sample reviews...", max_entries=1)
def sample_pool_spark(source_key, _data_sdf):
    keep = ["full_review_text", "rating", "sentiment", "word_count", "caps_ratio", "exclamation_count", "hype_word_count"]
    has_fake = "is_fake" in _data_sdf.columns
    if has_fake:
        keep.append("is_fake")
        part_cols = ["sentiment", "is_fake"]
    else:
        part_cols = ["sentiment"]

    w = Window.partitionBy(*part_cols).orderBy(F.hash(F.lit(RANDOM_STATE), F.col("full_review_text")))
    diverse_pd = (
        _data_sdf.select(*keep)
        .withColumn("_rn", F.row_number().over(w))
        .filter(F.col("_rn") <= 80)
        .drop("_rn")
        .toPandas()
    )
    return build_diverse_sample_pool(diverse_pd, per_bucket=80)


def sample_groups_spark(sdf, max_rows):
    total = sdf.count()
    if max_rows is None or total <= max_rows:
        return sdf
    cut = max(1, int(1000 * max_rows / total))
    return sdf.filter(F.pmod(F.hash(F.lit(RANDOM_STATE), F.col("group")), F.lit(1000)) < cut)


def split_holdout_spark(sdf):
    bucket = F.pmod(F.hash(F.lit(HOLDOUT_SEED), F.col("group")), F.lit(100))
    flagged = sdf.withColumn("_bucket", bucket)
    dev = flagged.filter(F.col("_bucket") >= 20).drop("_bucket")
    hold = flagged.filter(F.col("_bucket") < 20).drop("_bucket")
    return dev, hold


def prepare_features_spark(train_sdf, test_sdf, num_cols, label_col, max_features=15000, scaler="minmax", min_df=5):
    tok = SparkTokenizer(inputCol="text_tfidf", outputCol="_uni")
    ng = SparkNGram(n=2, inputCol="_uni", outputCol="_bi")

    def to_tokens(df):
        return ng.transform(tok.transform(df)).withColumn("_tokens", F.concat("_uni", "_bi"))

    tr, te = to_tokens(train_sdf), to_tokens(test_sdf)

    cv = SparkCountVectorizer(inputCol="_tokens", outputCol="_tf", vocabSize=max_features, minDF=min_df).fit(tr)
    idf = SparkIDF(inputCol="_tf", outputCol="_tfidf").fit(cv.transform(tr))

    asm = SparkVectorAssembler(inputCols=num_cols, outputCol="_num_raw", handleInvalid="keep")
    if scaler == "minmax":
        sc = SparkMinMaxScaler(inputCol="_num_raw", outputCol="_num_scaled").fit(asm.transform(tr))
    else:
        sc = SparkStandardScaler(inputCol="_num_raw", outputCol="_num_scaled", withMean=True, withStd=True).fit(
            asm.transform(tr)
        )

    final_asm = SparkVectorAssembler(inputCols=["_tfidf", "_num"], outputCol="features")

    def finish(df):
        df = idf.transform(cv.transform(df))
        df = sc.transform(asm.transform(df))
        if scaler == "minmax":
            arr = F.transform(
                vector_to_array("_num_scaled"), lambda x: F.least(F.greatest(x, F.lit(0.0)), F.lit(1.0))
            )
            df = df.withColumn("_num", array_to_vector(arr))
        else:
            df = df.withColumn("_num", F.col("_num_scaled"))
        df = df.withColumn("_id", F.monotonically_increasing_id())
        return final_asm.transform(df).select("_id", "features", F.col(label_col).cast("double").alias("label"))

    return finish(tr), finish(te), (tok, ng, cv, idf, sc, scaler, num_cols)


def transform_single_spark(stages, single_sdf):
    tok, ng, cv, idf, sc, scaler, num_cols = stages
    df = ng.transform(tok.transform(single_sdf)).withColumn("_tokens", F.concat("_uni", "_bi"))
    df = idf.transform(cv.transform(df))
    asm = SparkVectorAssembler(inputCols=num_cols, outputCol="_num_raw", handleInvalid="keep")
    df = sc.transform(asm.transform(df))
    if scaler == "minmax":
        arr = F.transform(vector_to_array("_num_scaled"), lambda x: F.least(F.greatest(x, F.lit(0.0)), F.lit(1.0)))
        df = df.withColumn("_num", array_to_vector(arr))
    else:
        df = df.withColumn("_num", F.col("_num_scaled"))
    final_asm = SparkVectorAssembler(inputCols=["_tfidf", "_num"], outputCol="features")
    return final_asm.transform(df)


def add_class_weights_spark(df, label_col="label", power=1.0):
    counts = {r[0]: r[1] for r in df.groupBy(label_col).count().collect()}
    n, k = sum(counts.values()), len(counts)
    mapping = F.create_map(*[x for c, v in counts.items() for x in (F.lit(float(c)), F.lit((n / (k * v)) ** power))])
    return df.withColumn("weight", mapping[F.col(label_col)])


def collect_probs_spark(model, df):
    pdf = (
        model.transform(df)
        .select("_id", "label", vector_to_array("probability").alias("p"))
        .orderBy("_id")
        .toPandas()
    )
    return pdf["label"].to_numpy().astype(int), np.vstack(pdf["p"].to_numpy())


def tree_view_spark(df, stages, n_num, k=TREE_TEXT_FEATURES):
    cv_stage = stages[2]
    vocab = len(cv_stage.vocabulary)
    idx = list(range(min(k, vocab))) + list(range(vocab, vocab + n_num))
    sl = SparkVectorSlicer(inputCol="features", outputCol="tree_features", indices=idx)
    cols = [c for c in df.columns if c != "features"]
    return sl.transform(df).select(*cols, F.col("tree_features").alias("features"))


def fit_sentiment_spark(cfg, train_df, n_train):
    weighted = add_class_weights_spark(train_df, power=cfg["weight_power"])
    if cfg["model"] == "Logistic Regression":
        est = SparkLogisticRegression(
            family="multinomial",
            maxIter=100,
            regParam=cfg["param"] / max(n_train, 1),
            elasticNetParam=0.0,
            tol=1e-4,
            weightCol="weight",
        )
    else:
        est = SparkNaiveBayes(smoothing=cfg["param"], modelType="multinomial", weightCol="weight")
    return est.fit(weighted)


def cv_sentiment_spark(dev_sdf, configs, folds, progress, label):
    dev_folded = dev_sdf.withColumn("_fold", F.pmod(F.hash(F.lit(RANDOM_STATE), F.col("group")), F.lit(folds))).cache()
    truths, probs = {}, [[] for _ in configs]
    groups = {}
    for i, c in enumerate(configs):
        groups.setdefault((c["vocab"], c["min_df"], c["features"]), []).append(i)

    done, total = 0, len(groups) * folds
    for (vocab, min_df, feats), members in groups.items():
        for fold in range(folds):
            progress.progress(done / total, text=f"[PySpark] {label}: fold {done + 1} of {total}")
            X_tr, X_va, _ = prepare_features_spark(
                dev_folded.filter(F.col("_fold") != fold),
                dev_folded.filter(F.col("_fold") == fold),
                FEATURE_SETS[feats],
                "sentiment",
                max_features=vocab,
                min_df=min_df,
            )
            X_tr, X_va = X_tr.cache(), X_va.cache()
            n_tr = X_tr.count()
            for i in members:
                y_va, p = collect_probs_spark(fit_sentiment_spark(configs[i], X_tr, n_tr), X_va)
                truths[(i, fold)] = y_va
                probs[i].append(p)
            X_tr.unpersist()
            X_va.unpersist()
            done += 1
    dev_folded.unpersist()

    rows = []
    for i, c in enumerate(configs):
        y = np.concatenate([truths[(i, f)] for f in range(folds)])
        p = np.vstack(probs[i])
        pred = p.argmax(axis=1)
        rows.append(
            {
                **c,
                "Accuracy": accuracy_score(y, pred),
                "Macro_F1": f1_score(y, pred, average="macro"),
                "Neutral_F1": f1_score(y, pred, labels=[1], average="macro"),
                "ROC_AUC": roc_auc_score(y, p, multi_class="ovr"),
            }
        )
    return pd.DataFrame(rows)


def train_sentiment_spark(data_sdf, max_rows, folds, tune, progress):
    df = sample_groups_spark(data_sdf, max_rows)
    dev, hold = split_holdout_spark(df)
    dev, hold = dev.cache(), hold.cache()
    dev_rows, hold_rows = dev.count(), hold.count()

    lr = {
        "model": "Logistic Regression",
        "param": 1.0,
        "weight_power": 1.0,
        "vocab": 10000,
        "min_df": 5,
        "features": "5 features",
    }
    nb = {**lr, "model": "Naive Bayes", "param": 0.5, "weight_power": 0.0}
    configs = [lr, nb]
    if tune:
        configs += [
            {**lr, "param": r, "weight_power": w}
            for r in (1.0, 10.0)
            for w in (0.5, 1.0)
            if not (r == 1.0 and w == 1.0)
        ]
        configs += [
            {**nb, "param": s, "weight_power": w}
            for s in (0.5, 1.0)
            for w in (0.0, 0.5)
            if not (s == 0.5 and w == 0.0)
        ]
    table = cv_sentiment_spark(dev, configs, folds, progress, "Comparing Spark models")
    baseline = table.iloc[:2].sort_values("Macro_F1", ascending=False).iloc[0]
    floor = baseline["Macro_F1"] - MAX_F1_DROP

    def pick(t):
        return t[t["Macro_F1"] >= floor].sort_values(["Accuracy", "Macro_F1"], ascending=False).iloc[0]

    if tune:
        first = {k: pick(table)[k] for k in CONFIG_KEYS}
        step2 = [
            {**first, "vocab": v, "min_df": m, "features": f}
            for v, m in ((10000, 5), (20000, 3))
            for f in FEATURE_SETS
        ]
        table = pd.concat([table, cv_sentiment_spark(dev, step2, folds, progress, "Tuning Spark features")])
        table = table.drop_duplicates(subset=CONFIG_KEYS).reset_index(drop=True)
        best = {k: pick(table)[k] for k in CONFIG_KEYS}
    else:
        best = {k: baseline[k] for k in CONFIG_KEYS}

    progress.progress(1.0, text="[PySpark] Training final Spark model on holdout...")
    X_fit, X_test, stages = prepare_features_spark(
        dev,
        hold,
        FEATURE_SETS[best["features"]],
        "sentiment",
        max_features=int(best["vocab"]),
        min_df=int(best["min_df"]),
    )
    X_fit, X_test = X_fit.cache(), X_test.cache()
    model = fit_sentiment_spark(best, X_fit, X_fit.count())
    y_test, p_test = collect_probs_spark(model, X_test)
    X_fit.unpersist()
    X_test.unpersist()
    dev.unpersist()
    hold.unpersist()
    return {
        "engine": "pyspark",
        "table": table,
        "best": best,
        "model": model,
        "stages": stages,
        "y": y_test,
        "pred": p_test.argmax(axis=1),
        "dev_rows": dev_rows,
        "hold_rows": hold_rows,
    }


def make_fake_models_spark(n_tr, final=False):
    return {
        "lr": SparkLogisticRegression(
            family="binomial", maxIter=200 if final else 120, regParam=1.0 / max(n_tr, 1), tol=1e-4, weightCol="weight"
        ),
        "gbt": SparkGBTClassifier(
            maxIter=45 if final else 30,
            stepSize=0.12,
            maxDepth=5,
            maxBins=32,
            subsamplingRate=0.8,
            featureSubsetStrategy="0.15",
            weightCol="weight",
            seed=RANDOM_STATE,
        ),
        "rf": SparkRandomForestClassifier(
            numTrees=40 if final else 30,
            maxDepth=10,
            featureSubsetStrategy="sqrt",
            subsamplingRate=0.25,
            minInstancesPerNode=2,
            maxBins=32,
            weightCol="weight",
            seed=RANDOM_STATE,
        ),
    }


SPARK_FAKE_LABELS = {
    "lr": "Logistic Regression",
    "gbt": "GBT (Spark LightGBM substitute)",
    "rf": "Random Forest",
}


def train_fake_spark(data_sdf, max_rows, folds, cv_fraction, progress):
    df = sample_groups_spark(data_sdf, max_rows)
    dev, hold = split_holdout_spark(df)
    dev, hold = dev.cache(), hold.cache()
    dev_rows, hold_rows = dev.count(), hold.count()

    cut = max(1, int(100 * cv_fraction))
    cv_df = (
        dev.filter(F.pmod(F.hash(F.lit(7), F.col("group")), F.lit(100)) < cut)
        .withColumn("_fold", F.pmod(F.hash(F.lit(RANDOM_STATE), F.col("group")), F.lit(folds)))
        .cache()
    )
    cv_rows = cv_df.count()

    oof = {"lr": [], "gbt": [], "rf": []}
    y_cv_parts, records = [], []

    for fold in range(folds):
        tr_raw, va_raw = cv_df.filter(F.col("_fold") != fold), cv_df.filter(F.col("_fold") == fold)
        X_tr, X_va, stg = prepare_features_spark(
            tr_raw, va_raw, ALL_FEATURES, "is_fake", max_features=10000, scaler="standard"
        )
        X_tr = add_class_weights_spark(X_tr).cache()
        X_va = X_va.cache()
        n_tr = X_tr.count()
        T_tr = tree_view_spark(X_tr, stg, len(ALL_FEATURES)).cache()
        T_va = tree_view_spark(X_va, stg, len(ALL_FEATURES)).cache()
        T_tr.count()
        T_va.count()

        ests = make_fake_models_spark(n_tr, final=False)
        y_va_fold = None
        for key in ("lr", "gbt", "rf"):
            progress.progress(fold / (folds + 1), text=f"[PySpark] Fold {fold + 1}/{folds}: {SPARK_FAKE_LABELS[key]}")
            tr_df, va_df = (X_tr, X_va) if key == "lr" else (T_tr, T_va)
            m = ests[key].fit(tr_df)
            y_tr, p_tr_mat = collect_probs_spark(m, tr_df)
            y_va, p_va_mat = collect_probs_spark(m, va_df)
            p_tr, p_va = p_tr_mat[:, 1], p_va_mat[:, 1]
            oof[key].append(p_va)
            y_va_fold = y_va
            records.append(
                {
                    "Model": SPARK_FAKE_LABELS[key],
                    "Train_F1": f1_score(y_tr, p_tr >= 0.5),
                    "Val_F1": f1_score(y_va, p_va >= 0.5),
                    "Train_AUC": roc_auc_score(y_tr, p_tr),
                    "Val_AUC": roc_auc_score(y_va, p_va),
                }
            )
        y_cv_parts.append(y_va_fold)
        X_tr.unpersist()
        X_va.unpersist()
        T_tr.unpersist()
        T_va.unpersist()

    cv_df.unpersist()
    y_cv = np.concatenate(y_cv_parts)
    oof_arr = {k: np.concatenate(oof[k]) for k in ("lr", "gbt", "rf")}

    overfit = pd.DataFrame(records).groupby("Model").mean()
    overfit["F1_gap"] = overfit["Train_F1"] - overfit["Val_F1"]
    overfit["AUC_gap"] = overfit["Train_AUC"] - overfit["Val_AUC"]

    candidates = {SPARK_FAKE_LABELS[k]: {k: 1.0} for k in oof_arr}
    for tree in ("gbt", "rf"):
        for w in (0.3, 0.5, 0.7):
            name = f"Hybrid LR+{SPARK_FAKE_LABELS[tree]} ({w} / {round(1 - w, 1)})"
            candidates[name] = {"lr": w, tree: 1 - w}

    def blend(weights, probs):
        return sum(w * probs[k] for k, w in weights.items())

    table = pd.DataFrame([{"Candidate": n, **binary_scores(y_cv, blend(w, oof_arr))} for n, w in candidates.items()])
    table = table.sort_values(["ROC_AUC", "F1"], ascending=False).reset_index(drop=True)
    winner = table.loc[0, "Candidate"]
    weights = candidates[winner]
    oof_winner = blend(weights, oof_arr)
    threshold = max(np.arange(0.35, 0.71, 0.05).round(2), key=lambda t: f1_score(y_cv, oof_winner >= t))

    progress.progress(folds / (folds + 1), text="[PySpark] Training final Spark winner on holdout...")
    X_dev_f, X_hold_f, stages = prepare_features_spark(
        dev, hold, ALL_FEATURES, "is_fake", max_features=15000, scaler="standard"
    )
    X_dev_f = add_class_weights_spark(X_dev_f).cache()
    X_hold_f = X_hold_f.cache()
    n_dev_f = X_dev_f.count()
    T_dev_f = tree_view_spark(X_dev_f, stages, len(ALL_FEATURES)).cache()
    T_hold_f = tree_view_spark(X_hold_f, stages, len(ALL_FEATURES)).cache()
    T_dev_f.count()
    T_hold_f.count()

    ests_final = make_fake_models_spark(n_dev_f, final=True)
    models = {}
    hold_probs = {}
    y_hold = None
    for k in weights:
        tr_df, ho_df = (X_dev_f, X_hold_f) if k == "lr" else (T_dev_f, T_hold_f)
        m = ests_final[k].fit(tr_df)
        models[k] = m
        y_hold, p_mat = collect_probs_spark(m, ho_df)
        hold_probs[k] = p_mat[:, 1]

    p_hold = blend(weights, hold_probs)
    X_dev_f.unpersist()
    X_hold_f.unpersist()
    T_dev_f.unpersist()
    T_hold_f.unpersist()
    dev.unpersist()
    hold.unpersist()
    progress.progress(1.0, text="Done")

    return {
        "engine": "pyspark",
        "table": table,
        "overfit": overfit,
        "winner": winner,
        "weights": weights,
        "threshold": float(threshold),
        "models": models,
        "stages": stages,
        "y": y_hold,
        "p": p_hold,
        "pred": (p_hold >= threshold).astype(int),
        "metrics": binary_scores(y_hold, p_hold, threshold),
        "dev_rows": dev_rows,
        "hold_rows": hold_rows,
        "cv_rows": cv_rows,
    }


@st.cache_data(show_spinner="[PySpark] Scoring features with Spark Correlation...", max_entries=1)
def feature_analysis_spark(source_key, _data_sdf):
    sample = sample_groups_spark(_data_sdf, 20000)
    dev, _ = split_holdout_spark(sample)
    dev = dev.cache()

    assembled = SparkVectorAssembler(inputCols=ALL_FEATURES, outputCol="features", handleInvalid="keep").transform(
        dev.select(*[F.col(c).cast("double").alias(c) for c in ALL_FEATURES])
    )
    corr_array = SparkCorrelation.corr(assembled, "features", "pearson").head()[0].toArray()
    corr = pd.DataFrame(corr_array, index=ALL_FEATURES, columns=ALL_FEATURES)

    dev_pd = dev.select(*ALL_FEATURES, "sentiment").toPandas()
    dev.unpersist()
    x = dev_pd[ALL_FEATURES].astype(float)
    mi = pd.Series(
        mutual_info_classif(x, dev_pd["sentiment"].astype(int), random_state=RANDOM_STATE), index=ALL_FEATURES
    ).sort_values(ascending=False)

    remaining, pairs = set(ALL_FEATURES), []
    for i, left in enumerate(ALL_FEATURES):
        for right in ALL_FEATURES[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(value) > 0.85:
                pairs.append({"Feature A": left, "Feature B": right, "Correlation": round(float(value), 3)})
                if left in remaining and right in remaining:
                    remaining.remove(right if mi[left] >= mi[right] else left)
    return mi, corr, pd.DataFrame(pairs), [c for c in ALL_FEATURES if c in remaining]


# ==============================================================================
# 3. STREAMLIT UI
# ==============================================================================
def main():
    st.set_page_config(page_title="Review Analyzer (Pandas & PySpark)", layout="wide")
    st.title("Trust-Adjusted Review Analyzer")

    with st.sidebar:
        st.header("1. Analysis Engine")
        engine_choice = st.radio(
            "Switch analysis method",
            ["Pandas + scikit-learn", "PySpark + Spark ML"],
            index=0,
            help="Switch between in-memory Pandas/scikit-learn and distributed PySpark/Spark MLlib pipelines.",
        )
        engine = "pyspark" if engine_choice.startswith("PySpark") else "pandas"

        st.header("2. Data")
        path = st.text_input("CSV path on this machine", "public_reviews_dataset_cleaned.csv")
        upload = st.file_uploader("...or upload a CSV", type="csv")

        st.header("3. Training")
        choice = st.select_slider("Rows to train on", ["10,000", "25,000", "50,000", "All"], "25,000")
        max_rows = None if choice == "All" else int(choice.replace(",", ""))
        folds = st.slider("Cross-validation folds", 3, 5, 3)
        st.caption(f"Cloud safety cap: up to {MAX_CLOUD_ROWS:,} rows loaded into memory.")

    if engine == "pyspark" and not PYSPARK_AVAILABLE:
        st.error(
            "PySpark is not available in this environment. Ensure `pyspark` is in `requirements.txt` "
            f"and `default-jre-headless` is in `packages.txt`.\n\nDetails: `{PYSPARK_IMPORT_ERROR}`"
        )
        return

    if upload is not None:
        source, base_key = upload, f"upload:{upload.name}:{upload.size}:{upload.file_id}"
    elif Path(path).is_file():
        info = Path(path).stat()
        source, base_key = path, f"path:{Path(path).resolve()}:{info.st_size}:{info.st_mtime}"
    else:
        st.info(
            "Select **Pandas** or **PySpark** in the sidebar, then enter the path to your CSV or upload it. "
            "Both `public_reviews_dataset_cleaned.csv` and `reviews_full_merged.csv` work."
        )
        return

    key = f"{engine}:{base_key}"
    st.caption(f"Active engine: **{engine_choice}**")

    # Load, validate, clean & profile according to selected engine
    if engine == "pandas":
        raw_pd, repaired = load_csv_pd(key, source)
        cols = find_columns_from_list(raw_pd.columns)
        if not cols["text"] or not cols["rating"]:
            st.error("The CSV needs `review_text` and a rating column (`review_rating` or `star_rating`).")
            return
        if repaired:
            st.warning("The CSV was malformed, so it was read row by row. Bad rows were padded or truncated.")
        data_pd, steps = clean_reviews_pd(key, raw_pd)
        raw_rows, raw_cols = len(raw_pd), raw_pd.shape[1]
        clean_rows = len(data_pd)
        if clean_rows < 200 or data_pd["sentiment"].nunique() < 3:
            st.error("Need at least 200 clean reviews covering negative, neutral and positive ratings.")
            return
    else:
        raw_sdf = load_csv_spark(key, source)
        cols = find_columns_from_list(raw_sdf.columns)
        if not cols["text"] or not cols["rating"]:
            st.error("The CSV needs `review_text` and a rating column (`review_rating` or `star_rating`).")
            return
        data_sdf, steps = clean_reviews_spark(key, raw_sdf)
        raw_rows, raw_cols = raw_sdf.count(), len(raw_sdf.columns)
        clean_rows = data_sdf.count()
        if clean_rows < 200 or data_sdf.select("sentiment").distinct().count() < 3:
            st.error("Need at least 200 clean reviews covering negative, neutral and positive ratings.")
            return

    tabs = st.tabs(
        ["Overview", "Sample reviews", "Cleaning", "Features", "Sentiment", "Fake-review risk", "Try a review"]
    )

    with tabs[0]:
        if engine == "pandas":
            missing, duplicates, length_stats, words, numeric, text_summary = profile_pd(key, raw_pd)
            rating_counts = data_pd["rating"].value_counts().sort_index()
            sent_counts = data_pd["sentiment"].map(dict(enumerate(SENTIMENT_NAMES))).value_counts()
            fake_counts = (
                data_pd["is_fake"].map(dict(enumerate(FAKE_NAMES))).value_counts() if "is_fake" in data_pd else None
            )
        else:
            missing, duplicates, length_stats, words, numeric, text_summary = profile_spark(key, raw_sdf)
            rating_counts = data_sdf.groupBy("rating").count().toPandas().set_index("rating")["count"].sort_index()
            sent_pd = data_sdf.groupBy("sentiment").count().toPandas()
            sent_pd["label"] = sent_pd["sentiment"].map(dict(enumerate(SENTIMENT_NAMES)))
            sent_counts = sent_pd.set_index("label")["count"]
            if "is_fake" in data_sdf.columns:
                fk_pd = data_sdf.groupBy("is_fake").count().toPandas()
                fk_pd["label"] = fk_pd["is_fake"].map(dict(enumerate(FAKE_NAMES)))
                fake_counts = fk_pd.set_index("label")["count"]
            else:
                fake_counts = None

        a, b, c, d = st.columns(4)
        a.metric("Rows (loaded)", f"{raw_rows:,}")
        b.metric("Columns", raw_cols)
        c.metric("Duplicate rows", f"{duplicates:,}")
        d.metric("Clean rows", f"{clean_rows:,}")
        left, right = st.columns(2)
        left.subheader("Ratings")
        left.bar_chart(rating_counts)
        right.subheader("Sentiment")
        right.bar_chart(sent_counts)
        if fake_counts is not None:
            left.subheader("Fake label")
            left.bar_chart(fake_counts)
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

    with tabs[1]:
        st.subheader(f"Balanced Sample Reviews ({engine_choice})")
        st.caption(
            "Stratified sample across Positive, Neutral, and Negative reviews (and Real vs. Fake labels) "
            "so both good and bad examples are represented."
        )
        samples_df = sample_pool_pd(key, data_pd) if engine == "pandas" else sample_pool_spark(key, data_sdf)

        has_auth = "Authenticity" in samples_df.columns
        if has_auth:
            f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
            sel_sent = f1.multiselect("Sentiment category", SENTIMENT_NAMES, default=SENTIMENT_NAMES)
            sel_auth = f2.multiselect("Authenticity category", FAKE_NAMES, default=FAKE_NAMES)
            avail_ratings = sorted(samples_df["rating"].dropna().astype(int).unique().tolist())
            sel_ratings = f3.multiselect("Star rating", avail_ratings, default=avail_ratings)
            n_show = f4.slider("Samples to display", 10, 100, 30, 5)
        else:
            f1, f2, f3 = st.columns([2, 2, 2])
            sel_sent = f1.multiselect("Sentiment category", SENTIMENT_NAMES, default=SENTIMENT_NAMES)
            sel_auth = None
            avail_ratings = sorted(samples_df["rating"].dropna().astype(int).unique().tolist())
            sel_ratings = f2.multiselect("Star rating", avail_ratings, default=avail_ratings)
            n_show = f3.slider("Samples to display", 10, 100, 30, 5)

        filtered = samples_df[
            samples_df["Sentiment"].isin(sel_sent) & samples_df["rating"].astype(int).isin(sel_ratings)
        ]
        if has_auth and sel_auth is not None:
            filtered = filtered[filtered["Authenticity"].isin(sel_auth)]

        if filtered.empty:
            st.warning("No sample reviews match the selected category filters.")
        else:
            shown = filtered.head(n_show).copy()
            shown["rating"] = shown["rating"].astype(int)
            shown["caps_ratio"] = shown["caps_ratio"].round(3)
            display_cols = ["Sentiment"] + (["Authenticity"] if has_auth else []) + [
                "rating",
                "full_review_text",
                "word_count",
                "exclamation_count",
                "caps_ratio",
                "hype_word_count",
            ]
            rename_map = {
                "rating": "Rating",
                "full_review_text": "Review Text",
                "word_count": "Words",
                "exclamation_count": "Exclamations (!)",
                "caps_ratio": "Caps Ratio",
                "hype_word_count": "Hype Words",
            }
            st.caption(f"Showing {len(shown)} of {len(filtered)} matching balanced samples.")
            st.dataframe(shown[display_cols].rename(columns=rename_map), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.subheader(f"Rows left after each cleaning step ({engine_choice})")
        st.dataframe(steps, hide_index=True)
        if engine == "pandas":
            st.dataframe(data_pd[["full_review_text", "text_tfidf", "rating"]].head(20))
        else:
            st.dataframe(data_sdf.select("full_review_text", "text_tfidf", "rating").limit(20).toPandas())

    with tabs[3]:
        if engine == "pandas":
            mi, corr, pairs, selected = feature_analysis_pd(key, data_pd)
        else:
            mi, corr, pairs, selected = feature_analysis_spark(key, data_sdf)
        st.caption(f"Computed on the development split using **{engine_choice}**.")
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

    signature = (engine, key, max_rows, folds)

    with tabs[4]:
        st.write(
            f"**Engine:** {engine_choice} — Three classes from star rating: Logistic Regression vs Naive Bayes, "
            "with reviewer-grouped cross-validation and a 20% holdout."
        )
        tune = st.checkbox("Tune settings (slower)")
        if st.button(f"Train sentiment model ({engine_choice})", type="primary"):
            bar = st.progress(0.0)
            try:
                if engine == "pandas":
                    result = train_sentiment_pd(data_pd, max_rows, folds, tune, bar)
                else:
                    result = train_sentiment_spark(data_sdf, max_rows, folds, tune, bar)
                st.session_state["sentiment"] = {**result, "signature": signature}
            except Exception as error:
                st.error(f"Training failed: {error}")
            bar.empty()

        result = st.session_state.get("sentiment")
        if result and result["signature"] == signature:
            y, pred, best = result["y"], result["pred"], result["best"]
            st.success(
                f"[{engine_choice}] Chosen on validation: {best['model']} "
                f"(param {best['param']}, weight power {best['weight_power']}, "
                f"{best['vocab']} terms, {best['features']})"
            )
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

    with tabs[5]:
        has_fake_col = (
            ("is_fake" in data_pd and data_pd["is_fake"].nunique() >= 2)
            if engine == "pandas"
            else ("is_fake" in data_sdf.columns and data_sdf.select("is_fake").distinct().count() >= 2)
        )
        if not has_fake_col:
            st.info("This file has no usable fake / real label.")
        else:
            if engine == "pandas":
                st.write("Logistic Regression, LightGBM, Random Forest and weighted hybrids.")
                if LGBMClassifier is None:
                    st.warning("LightGBM is not installed, so it is left out.")
            else:
                st.write(
                    "Spark MLlib Logistic Regression, GBTClassifier (Spark LightGBM substitute), "
                    "Random Forest (1,000 sliced text features) and weighted hybrids."
                )
            st.caption(f"The label comes from `{cols['fake']}`. Treat it as a proxy, not proof that a review is fake.")
            fraction = st.slider("Share of development data used for cross-validation", 0.2, 1.0, 0.35, 0.05)
            if st.button(f"Train fake-risk models ({engine_choice})", type="primary"):
                bar = st.progress(0.0)
                try:
                    if engine == "pandas":
                        result = train_fake_pd(data_pd, max_rows, folds, fraction, bar)
                    else:
                        result = train_fake_spark(data_sdf, max_rows, folds, fraction, bar)
                    st.session_state["fake"] = {**result, "signature": signature}
                except Exception as error:
                    st.error(f"Training failed: {error}")
                bar.empty()

            result = st.session_state.get("fake")
            if result and result["signature"] == signature:
                st.success(f"[{engine_choice}] Chosen on validation: {result['winner']} at threshold {result['threshold']}")
                st.caption(
                    f"Development {result['dev_rows']:,}, cross-validation {result['cv_rows']:,}, "
                    f"holdout {result['hold_rows']:,} rows"
                )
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

    with tabs[6]:
        sentiment = st.session_state.get("sentiment")
        fake = st.session_state.get("fake")
        sentiment = sentiment if sentiment and sentiment["signature"] == signature else None
        fake = fake if fake and fake["signature"] == signature else None
        if not sentiment and not fake:
            st.info(f"Train a model in the Sentiment or Fake-review risk tab using **{engine_choice}** first.")
        else:
            title = st.text_input("Review title")
            body = st.text_area("Review text")
            if st.button("Analyze") and body.strip():
                full = f"{title.strip()} {body.strip()}".strip()
                row = add_features_pd(pd.DataFrame({"full_review_text": [full]}))
                row["text_tfidf"] = tfidf_clean(light_clean(full))

                if engine == "pandas":
                    if sentiment:
                        p = sentiment["model"].predict_proba(transform_pd(sentiment["stages"], row))[0]
                        st.subheader(f"Sentiment: {SENTIMENT_NAMES[int(p.argmax())]}")
                        st.bar_chart(pd.Series(p, index=SENTIMENT_NAMES), horizontal=True)
                    if fake:
                        x = transform_pd(fake["stages"], row)
                        risk = sum(w * fake["models"][k].predict_proba(x)[0, 1] for k, w in fake["weights"].items())
                        flag = "Flagged as likely fake" if risk >= fake["threshold"] else "Not flagged"
                        st.subheader(f"Fake-risk score: {risk:.2f} ({flag})")
                        st.progress(float(np.clip(risk, 0, 1)))
                else:
                    spark = get_spark()
                    single_sdf = spark.createDataFrame(row[["text_tfidf"] + ALL_FEATURES])
                    if sentiment:
                        feat_sdf = transform_single_spark(sentiment["stages"], single_sdf)
                        p = np.array(
                            sentiment["model"].transform(feat_sdf).select(vector_to_array("probability")).first()[0]
                        )
                        st.subheader(f"Sentiment: {SENTIMENT_NAMES[int(p.argmax())]}")
                        st.bar_chart(pd.Series(p, index=SENTIMENT_NAMES), horizontal=True)
                    if fake:
                        feat_sdf = transform_single_spark(fake["stages"], single_sdf)
                        risk = 0.0
                        for k, w in fake["weights"].items():
                            df_in = (
                                feat_sdf
                                if k == "lr"
                                else tree_view_spark(feat_sdf, fake["stages"], len(ALL_FEATURES))
                            )
                            prob1 = (
                                fake["models"][k].transform(df_in).select(vector_to_array("probability")).first()[0][1]
                            )
                            risk += w * float(prob1)
                        flag = "Flagged as likely fake" if risk >= fake["threshold"] else "Not flagged"
                        st.subheader(f"Fake-risk score: {risk:.2f} ({flag})")
                        st.progress(float(np.clip(risk, 0, 1)))

            if engine == "pandas" and st.button("Save trained models to the models folder"):
                Path("models").mkdir(exist_ok=True)
                for name, result in (("sentiment", sentiment), ("fake_risk", fake)):
                    if result:
                        keep = {
                            k: result[k]
                            for k in ("model", "models", "stages", "weights", "threshold", "best")
                            if k in result
                        }
                        joblib.dump(keep, f"models/{name}.joblib")
                st.success("Saved.")


if __name__ == "__main__":
    main()
