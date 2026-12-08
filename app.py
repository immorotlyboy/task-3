"""
Student Exam Performance & Success
Data preprocessing + visualizations (Streamlit app)

Run locally:   streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="Student Exam Performance", page_icon="🎓", layout="wide")
sns.set_theme(style="whitegrid", font_scale=1.0)

CSV_NAME = "Student Exam Performance & Success.csv"
CSV_PATH = Path(__file__).parent / CSV_NAME

NUMERIC_COLS = ["previous_gpa", "attendance_percentage", "sleep_hours", "time_management_score"]

# Logical ranges: values outside are errors -> NaN -> median
VALID_RANGES = {
    "attendance_percentage": (0, 100),
    "sleep_hours": (0, 24),
    "previous_gpa": (0, None),
    "time_management_score": (0, None),
}

CAT_COLS = [
    "gender", "education_level", "school_type", "family_income",
    "parent_education", "urban_rural", "class_participation",
    "study_consistency", "study_environment", "study_method",
    "revision_frequency", "notes_quality", "sleep_quality",
    "break_frequency", "motivation_level", "internet_access",
    "device_availability", "educational_app_usage", "exam_difficulty",
    "performance_grade", "pass_status", "performance_level",
]

PLACEHOLDERS = r"^\s*(missing|unknown_category|n/a|na|nan|null|\?|-)?\s*$"
MISSING_LABELS = ["Missing", "Unknown_Category", "N/A", "Na", "Nan", "Null", "", "?", "-"]

ORDINAL_MAPS = {
    "class_participation":   {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "study_consistency":     {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "revision_frequency":    {"Rarely": 0, "Weekly": 1, "Daily": 2, "Unknown": -1},
    "notes_quality":         {"Poor": 0, "Average": 1, "Excellent": 2, "Unknown": -1},
    "sleep_quality":         {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3, "Unknown": -1},
    "motivation_level":      {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "educational_app_usage": {"Low": 0, "Moderate": 1, "High": 2, "Unknown": -1},
    "exam_difficulty":       {"Easy": 0, "Medium": 1, "Hard": 2, "Unknown": -1},
    "performance_level":     {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "performance_grade":     {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4, "Unknown": -1},
}

BINARY_MAPS = {
    "pass_status":     {"Fail": 0, "Pass": 1, "Unknown": -1},
    "internet_access": {"No": 0, "N": 0, "0": 0, "False": 0,
                        "Yes": 1, "Y": 1, "1": 1, "True": 1,
                        "Unknown": -1},
}

NOMINAL_COLS = [
    "gender", "education_level", "school_type", "urban_rural",
    "study_environment", "study_method", "break_frequency",
    "device_availability", "family_income", "parent_education",
]

PROFILE_COLS = ["gender", "education_level", "school_type", "family_income",
                "parent_education", "urban_rural", "internet_access",
                "device_availability", "study_environment"]
HABIT_COLS = ["class_participation", "study_consistency", "study_method",
              "revision_frequency", "notes_quality", "sleep_quality",
              "break_frequency", "motivation_level", "educational_app_usage",
              "exam_difficulty"]


# --------------------------------------------------------------------------
# Data pipeline
# --------------------------------------------------------------------------
def missing_report(d: pd.DataFrame) -> pd.Series:
    """Missing per column: real NaN + placeholder strings + junk text in numeric columns."""
    miss = d.replace(PLACEHOLDERS, np.nan, regex=True).isna().sum()
    for c in NUMERIC_COLS:
        if c in d.columns:
            miss[c] = max(miss[c], pd.to_numeric(d[c], errors="coerce").isna().sum())
    return miss


def clean_data(raw: pd.DataFrame):
    """Cleaning + missing values + text standardization + duplicates."""
    df = raw.copy()
    log = {}

    # 1) wrong dtypes -> numeric
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2) invalid values -> NaN
    invalid_counts = {}
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        bad = pd.Series(False, index=df.index)
        if low is not None:
            bad |= df[col] < low
        if high is not None:
            bad |= df[col] > high
        invalid_counts[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    log["invalid_values"] = invalid_counts

    # 3) numeric missing -> median
    medians = {}
    for col in NUMERIC_COLS:
        if col in df.columns:
            medians[col] = float(df[col].median())
            df[col] = df[col].fillna(medians[col])
    log["medians"] = medians

    # 4) categorical: standardize text, missing -> 'Unknown'
    for col in [c for c in CAT_COLS if c in df.columns]:
        df[col] = df[col].astype("string").str.strip().str.title()
        df[col] = df[col].mask(df[col].isin(MISSING_LABELS)).fillna("Unknown")

    # 5) duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)
    return df, log


def encode_data(df: pd.DataFrame):
    """Ordinal + binary + one-hot encoding."""
    enc = df.copy()
    warnings_list = []

    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        if col not in enc.columns:
            continue
        encoded = enc[col].map(mapping)
        unmapped = enc.loc[encoded.isna(), col].unique()
        if len(unmapped) > 0:
            warnings_list.append(f"`{col}`: values not in the mapping -> {list(unmapped)}")
        enc[col] = encoded

    nominal = [c for c in NOMINAL_COLS if c in enc.columns]
    enc = pd.get_dummies(enc, columns=nominal, drop_first=True, dtype=int)
    return enc, warnings_list


@st.cache_data(show_spinner="Cleaning and encoding the data...")
def run_pipeline(raw: pd.DataFrame):
    clean, log = clean_data(raw)
    encoded, enc_warnings = encode_data(clean)
    return clean, encoded, log, enc_warnings


@st.cache_data
def read_csv_file(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------
# Plot helpers (each returns a matplotlib figure)
# --------------------------------------------------------------------------
def fig_missing(raw_missing: pd.Series):
    data = raw_missing[raw_missing > 0].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    if len(data) == 0:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.axis("off")
        return fig
    data.plot(kind="barh", color="tab:red", ax=ax)
    ax.bar_label(ax.containers[0], padding=3)
    ax.set_title("Missing values per column (before cleaning)")
    ax.set_xlabel("Number of missing values")
    fig.tight_layout()
    return fig


def fig_boxplots(data: pd.DataFrame, color: str, title: str):
    cols = [c for c in NUMERIC_COLS if c in data.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.8))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        sns.boxplot(y=data[col], ax=ax, color=color)
        ax.set_title(col)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig_before_after(raw_num: pd.DataFrame, clean: pd.DataFrame):
    cols = [c for c in NUMERIC_COLS if c in clean.columns]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(raw_num[col].dropna(), bins=30, color="tab:red", alpha=0.45, label="Before", ax=ax)
        sns.histplot(clean[col], bins=30, color="tab:blue", alpha=0.45, label="After", ax=ax)
        ax.set_title(col)
        ax.legend()
    fig.tight_layout()
    return fig


def fig_counts(data: pd.DataFrame, cols, ncols=3):
    cols = [c for c in cols if c in data.columns]
    if not cols:
        return None
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        sns.countplot(data=data, y=col, order=data[col].value_counts().index, ax=ax, color="tab:blue")
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def show(fig):
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)


# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------
st.title("🎓 Student Exam Performance & Success")
st.caption("Data preprocessing (cleaning, missing data, categorical encoding) with visualizations")

if CSV_PATH.exists():
    raw = read_csv_file(str(CSV_PATH))
else:
    st.info(f"`{CSV_NAME}` was not found next to the app. Upload it to continue.")
    uploaded = st.file_uploader("Upload the CSV file", type="csv")
    if uploaded is None:
        st.stop()
    raw = pd.read_csv(uploaded, low_memory=False)

missing_cols = [c for c in NUMERIC_COLS if c not in raw.columns]
if missing_cols:
    st.error(f"This file does not look like the expected dataset. Missing columns: {missing_cols}")
    st.stop()

clean, encoded, log, enc_warnings = run_pipeline(raw)
raw_num = raw[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
raw_missing = missing_report(raw)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows (raw)", f"{len(raw):,}")
c2.metric("Rows (clean)", f"{len(clean):,}", delta=f"-{log['duplicates_removed']} duplicates",
          delta_color="off")
c3.metric("Missing values (raw)", f"{int(raw_missing.sum()):,}")
c4.metric("Columns (encoded)", f"{encoded.shape[1]}")

tab_raw, tab_clean, tab_cat, tab_enc, tab_out = st.tabs(
    ["1. Raw data", "2. Cleaning", "3. Categorical columns", "4. Encoding", "5. Download"]
)

# ---- 1. Raw data -----------------------------------------------------------
with tab_raw:
    st.subheader("Raw data")
    st.dataframe(raw.head(100))

    left, right = st.columns(2)
    with left:
        st.markdown("**Missing values per column**")
        show(fig_missing(raw_missing))
    with right:
        st.markdown("**Data types (raw)**")
        st.dataframe(raw.dtypes.astype(str).rename("dtype").to_frame())
        st.caption("The 4 numeric columns are read as text because of junk values.")

    st.markdown("**Numeric columns before cleaning**")
    show(fig_boxplots(raw_num, "tab:red", "Numeric columns BEFORE cleaning"))

# ---- 2. Cleaning -----------------------------------------------------------
with tab_clean:
    st.subheader("What the cleaning did")
    a, b = st.columns(2)
    with a:
        st.markdown("**Invalid values set to missing**")
        st.dataframe(pd.Series(log["invalid_values"], name="count").to_frame())
    with b:
        st.markdown("**Median used to fill numeric columns**")
        st.dataframe(pd.Series(log["medians"], name="median").round(2).to_frame())

    remaining = int(clean.isnull().sum().sum())
    if remaining == 0:
        st.success(f"No missing values left. {log['duplicates_removed']} duplicate rows removed.")
    else:
        st.warning(f"{remaining} missing values are still left.")

    st.markdown("**Before vs after**")
    show(fig_before_after(raw_num, clean))
    show(fig_boxplots(clean, "tab:blue", "Numeric columns AFTER cleaning"))

    with st.expander("Cleaned data"):
        st.dataframe(clean.head(100))

# ---- 3. Categorical columns --------------------------------------------------
with tab_cat:
    st.subheader("Categorical columns (cleaned text)")
    st.markdown("**Student profile**")
    show(fig_counts(clean, PROFILE_COLS))
    st.markdown("**Study habits**")
    show(fig_counts(clean, HABIT_COLS))

    if "pass_status" in clean.columns:
        st.subheader("Relationship with the results")
        show(fig_counts(clean, ["pass_status", "performance_level", "performance_grade"]))

        fig, axes = plt.subplots(1, len(NUMERIC_COLS), figsize=(4 * len(NUMERIC_COLS), 3.8))
        for ax, col in zip(np.atleast_1d(axes), NUMERIC_COLS):
            sns.boxplot(data=clean, x="pass_status", y=col, ax=ax)
            ax.set_title(col)
        fig.suptitle("Numeric features by pass status")
        fig.tight_layout()
        show(fig)

        options = [c for c in HABIT_COLS + PROFILE_COLS if c in clean.columns]
        chosen = st.selectbox("Pass / fail share inside each category of:", options,
                              index=options.index("study_consistency") if "study_consistency" in options else 0)
        share = pd.crosstab(clean[chosen], clean["pass_status"], normalize="index") * 100
        fig, ax = plt.subplots(figsize=(7, 3.8))
        share.plot(kind="bar", stacked=True, ax=ax, rot=0)
        ax.set_ylabel("% of students")
        ax.set_xlabel("")
        ax.set_title(f"pass_status by {chosen}")
        fig.tight_layout()
        show(fig)

# ---- 4. Encoding -------------------------------------------------------------
with tab_enc:
    st.subheader("Categorical encoding")
    st.markdown(
        "- **Ordinal** (Low < Medium < High, grades ...): mapped to 0, 1, 2 ...\n"
        "- **Binary** (Pass/Fail, Yes/No): mapped to 0 / 1\n"
        "- **One-hot** (gender, school type ...): one 0/1 column per category (first one dropped)\n"
        "- `Unknown` is encoded as **-1**"
    )
    for w in enc_warnings:
        st.warning(w)
    if not enc_warnings:
        st.success("Every value was found in the mappings.")

    st.dataframe(encoded.head(100))
    st.write("Shape:", encoded.shape,
             "| Missing values:", int(encoded.isnull().sum().sum()),
             "| Non-numeric columns:", list(encoded.select_dtypes(exclude="number").columns))

    ordered = [c for c in list(ORDINAL_MAPS) + list(BINARY_MAPS) if c in encoded.columns]
    corr_df = encoded[[c for c in NUMERIC_COLS if c in encoded.columns] + ordered].copy()
    corr_df[ordered] = corr_df[ordered].replace(-1, np.nan)   # 'Unknown' shouldn't distort the correlation
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.5, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation matrix of the encoded features")
    fig.tight_layout()
    show(fig)

# ---- 5. Download -------------------------------------------------------------
with tab_out:
    st.subheader("Download the results")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Cleaned data (CSV)", clean.to_csv(index=False).encode("utf-8"),
                       file_name="student_exam_cleaned.csv", mime="text/csv")
    d2.download_button("⬇️ Encoded data (CSV)", encoded.to_csv(index=False).encode("utf-8"),
                       file_name="student_exam_encoded.csv", mime="text/csv")
