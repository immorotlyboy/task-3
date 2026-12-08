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

ID_COL = "student_id"

# numeric columns that are stored as text in the raw file (junk like "  missing  ")
TEXT_NUMERIC_COLS = ["previous_gpa", "attendance_percentage", "sleep_hours", "time_management_score"]

# Logical range of every numeric column. Values outside the range are data errors
# (age = -5 or 150, attendance = 150, exam_score = -10 or 120, ...) -> NaN -> filled.
VALID_RANGES = {
    "age": (5, 100),
    "previous_exam_score": (0, 100),
    "previous_gpa": (0, 4),
    "attendance_percentage": (0, 100),
    "assignment_completion_rate": (0, 100),
    "study_hours_per_day": (0, 24),
    "self_study_hours": (0, 24),
    "online_learning_hours": (0, 24),
    "online_course_hours": (0, 24),
    "sleep_hours": (0, 24),
    "daily_screen_time": (0, 24),
    "physical_activity_hours": (0, 24),
    "time_management_score": (0, 100),
    "exam_score": (0, 100),
    "stress_level": (0, 10),
    "exam_anxiety_level": (0, 10),
    "practice_tests_completed": (0, None),
    "exam_preparation_days": (0, None),
    "questions_attempted": (0, None),
    "questions_correct": (0, None),
}

# These two depend on how the student performed, so a missing/invalid value is filled
# with the median of the SAME performance grade (more accurate than one global median).
GROUP_FILL = {"exam_score": "performance_grade", "questions_correct": "performance_grade"}

PLACEHOLDERS = r"^\s*(missing|unknown_category|n/a|na|nan|null|\?|-)?\s*$"
MISSING_LABELS = ["Missing", "Unknown_Category", "N/A", "Na", "Nan", "Null", "", "?", "-"]

# Ordered categories -> ordinal encoding ('Unknown' = -1)
ORDINAL_MAPS = {
    "family_income":         {"Low": 0, "Lower-Middle": 1, "Middle": 2, "Upper-Middle": 3, "High": 4, "Unknown": -1},
    "parent_education":      {"High School": 0, "Associate": 1, "Bachelor": 2, "Master": 3, "Doctorate": 4, "Unknown": -1},
    "class_participation":   {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "study_consistency":     {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "study_environment":     {"Noisy": 0, "Moderate": 1, "Quiet": 2, "Unknown": -1},
    "revision_frequency":    {"Rarely": 0, "Weekly": 1, "Daily": 2, "Unknown": -1},
    "notes_quality":         {"Poor": 0, "Average": 1, "Excellent": 2, "Unknown": -1},
    "sleep_quality":         {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3, "Unknown": -1},
    "break_frequency":       {"Rarely": 0, "Occasionally": 1, "Frequently": 2, "Unknown": -1},
    "motivation_level":      {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "educational_app_usage": {"Low": 0, "Moderate": 1, "High": 2, "Unknown": -1},
    "exam_difficulty":       {"Easy": 0, "Medium": 1, "Hard": 2, "Unknown": -1},
    "performance_level":     {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "performance_grade":     {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4, "Unknown": -1},
}

# Two values -> binary encoding
BINARY_MAPS = {
    "education_level": {"High School": 0, "Undergraduate": 1, "Unknown": -1},
    "pass_status":     {"Fail": 0, "Pass": 1, "Unknown": -1},
    "internet_access": {"No": 0, "N": 0, "0": 0, "False": 0,
                        "Yes": 1, "Y": 1, "1": 1, "True": 1,
                        "Unknown": -1},
}
# every other text column (gender, school_type, urban_rural, study_method,
# device_availability, ...) has no order -> one-hot encoding

PROFILE_COLS = ["gender", "education_level", "school_type", "family_income",
                "parent_education", "urban_rural", "internet_access",
                "device_availability", "study_environment"]
HABIT_COLS = ["class_participation", "study_consistency", "study_method",
              "revision_frequency", "notes_quality", "sleep_quality",
              "break_frequency", "motivation_level", "educational_app_usage",
              "exam_difficulty"]
# columns that had impossible values -> shown in the before/after plots
INSPECT_COLS = ["age", "attendance_percentage", "sleep_hours", "physical_activity_hours",
                "exam_score", "questions_correct", "previous_gpa", "time_management_score"]
KEY_FEATURES = ["previous_exam_score", "previous_gpa", "attendance_percentage",
                "assignment_completion_rate", "study_hours_per_day", "sleep_hours"]


# --------------------------------------------------------------------------
# Data pipeline
# --------------------------------------------------------------------------
def numeric_columns(d: pd.DataFrame):
    return [c for c in d.columns
            if c in TEXT_NUMERIC_COLS or pd.api.types.is_numeric_dtype(d[c])]


def missing_report(d: pd.DataFrame) -> pd.Series:
    """Missing per column: real NaN + placeholder strings + junk text in numeric columns."""
    miss = d.replace(PLACEHOLDERS, np.nan, regex=True).isna().sum()
    for c in TEXT_NUMERIC_COLS:
        if c in d.columns:
            miss[c] = max(miss[c], pd.to_numeric(d[c], errors="coerce").isna().sum())
    return miss


def clean_data(raw: pd.DataFrame):
    """Duplicates, data types, invalid values, missing values, text standardization."""
    log = {}

    # 1) exact duplicate rows
    df = raw.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = len(raw) - len(df)

    # 2) text columns that are really numbers -> numeric (junk becomes NaN)
    for col in TEXT_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    num_cols = numeric_columns(df)

    # 3) categorical columns: unify text, any kind of "missing" -> 'Unknown'
    cat_cols = [c for c in df.columns if c not in num_cols and c != ID_COL]
    for col in cat_cols:
        df[col] = df[col].astype("string").str.strip().str.title()
        df[col] = df[col].mask(df[col].isin(MISSING_LABELS)).fillna("Unknown")

    # 4) impossible numeric values -> NaN
    invalid = {}
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        bad = pd.Series(False, index=df.index)
        if low is not None:
            bad |= df[col] < low
        if high is not None:
            bad |= df[col] > high
        invalid[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    if {"questions_correct", "questions_attempted"} <= set(df.columns):
        bad = df["questions_correct"] > df["questions_attempted"]      # cannot answer more than attempted
        invalid["questions_correct (> attempted)"] = int(bad.sum())
        df.loc[bad, "questions_correct"] = np.nan
    log["invalid_values"] = {k: v for k, v in invalid.items() if v > 0}

    # 5) numeric missing values -> median (grouped by grade for the outcome-related columns)
    filled, medians = {}, {}
    for col in num_cols:
        n_missing = int(df[col].isna().sum())
        if n_missing == 0:
            continue
        filled[col] = n_missing
        medians[col] = float(df[col].median())
        group = GROUP_FILL.get(col)
        if group in df.columns:
            df[col] = df[col].fillna(df.groupby(group)[col].transform("median"))
        df[col] = df[col].fillna(medians[col])
    # whole-number columns (age, questions_correct, ...) go back to integers after the fill
    for col in num_cols:
        if pd.api.types.is_integer_dtype(raw[col]):
            df[col] = df[col].round().astype(int)
    log["filled"] = filled
    log["medians"] = medians
    return df, log, cat_cols


def encode_data(df: pd.DataFrame, cat_cols):
    """Ordinal + binary + one-hot encoding."""
    enc = df.drop(columns=[ID_COL], errors="ignore")        # an ID is not a feature
    warn = []

    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        if col not in enc.columns:
            continue
        encoded = enc[col].map(mapping)
        unmapped = enc.loc[encoded.isna(), col].unique()
        if len(unmapped) > 0:
            warn.append(f"`{col}`: values not in the mapping -> {list(unmapped)}")
        enc[col] = encoded

    nominal = [c for c in cat_cols if c in enc.columns and c not in ORDINAL_MAPS and c not in BINARY_MAPS]
    enc = pd.get_dummies(enc, columns=nominal, drop_first=True, dtype=int)
    return enc, warn, nominal


@st.cache_data(show_spinner="Cleaning and encoding the data...")
def run_pipeline(raw: pd.DataFrame):
    clean, log, cat_cols = clean_data(raw)
    encoded, enc_warnings, nominal = encode_data(clean, cat_cols)
    log["nominal"] = nominal
    return clean, encoded, log, enc_warnings


@st.cache_data
def read_csv_file(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data
def to_csv_bytes(d: pd.DataFrame) -> bytes:
    return d.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------
# Plot helpers (each returns a matplotlib figure)
# --------------------------------------------------------------------------
def grid(n, ncols, w, h):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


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


def fig_boxplots(data: pd.DataFrame, cols, color: str, title: str, ncols=4):
    cols = [c for c in cols if c in data.columns]
    fig, axes = grid(len(cols), ncols, 3.6, 3.4)
    for ax, col in zip(axes, cols):
        sns.boxplot(y=data[col], ax=ax, color=color)
        ax.set_title(col)
        ax.set_ylabel("")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig_before_after(raw_num: pd.DataFrame, clean: pd.DataFrame, cols, ncols=4):
    cols = [c for c in cols if c in clean.columns]
    fig, axes = grid(len(cols), ncols, 3.8, 3.2)
    for ax, col in zip(axes, cols):
        sns.histplot(raw_num[col].dropna(), bins=30, color="tab:red", alpha=0.45, label="Before", ax=ax)
        sns.histplot(clean[col], bins=30, color="tab:blue", alpha=0.45, label="After", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_counts(data: pd.DataFrame, cols, ncols=3):
    cols = [c for c in cols if c in data.columns]
    if not cols:
        return None
    fig, axes = grid(len(cols), ncols, 4.5, 3)
    for ax, col in zip(axes, cols):
        sns.countplot(data=data, y=col, order=data[col].value_counts().index, ax=ax, color="tab:blue")
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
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

absent = [c for c in TEXT_NUMERIC_COLS if c not in raw.columns]
if absent:
    st.error(f"This file does not look like the expected dataset. Missing columns: {absent}")
    st.stop()

clean, encoded, log, enc_warnings = run_pipeline(raw)
inspect_cols = [c for c in INSPECT_COLS if c in raw.columns]
raw_num = raw[inspect_cols].apply(pd.to_numeric, errors="coerce")
raw_missing = missing_report(raw)
n_invalid = sum(log["invalid_values"].values())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows (raw)", f"{len(raw):,}")
c2.metric("Rows (clean)", f"{len(clean):,}", delta=f"-{log['duplicates_removed']} duplicates", delta_color="off")
c3.metric("Missing values (raw)", f"{int(raw_missing.sum()):,}")
c4.metric("Impossible values fixed", f"{n_invalid:,}")
c5.metric("Columns (encoded)", f"{encoded.shape[1]}")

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
        st.dataframe(raw.dtypes.astype(str).rename("dtype").to_frame(), height=320)
        st.caption("4 numeric columns are read as text because of junk values like `missing`.")

    st.markdown("**Numeric columns before cleaning** (look at the impossible values)")
    show(fig_boxplots(raw_num, inspect_cols, "tab:red", "BEFORE cleaning"))

# ---- 2. Cleaning -----------------------------------------------------------
with tab_clean:
    st.subheader("What the cleaning did")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Impossible values -> missing**")
        st.dataframe(pd.Series(log["invalid_values"], name="count").to_frame())
    with b:
        st.markdown("**Missing numeric values filled**")
        st.dataframe(pd.Series(log["filled"], name="filled").to_frame())
    with c:
        st.markdown("**Median used**")
        st.dataframe(pd.Series(log["medians"], name="median").round(2).to_frame())
    st.caption("`exam_score` and `questions_correct` are filled with the median of the same "
               "`performance_grade`; every other column uses its overall median.")

    remaining = int(clean.isnull().sum().sum())
    if remaining == 0:
        st.success(f"No missing values left. {log['duplicates_removed']} duplicate rows removed.")
    else:
        st.warning(f"{remaining} missing values are still left.")

    st.markdown("**Before vs after**")
    show(fig_before_after(raw_num, clean, inspect_cols))
    show(fig_boxplots(clean, inspect_cols, "tab:blue", "AFTER cleaning"))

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

        feats = [c for c in KEY_FEATURES if c in clean.columns]
        fig, axes = grid(len(feats), 3, 4.5, 3.4)
        for ax, col in zip(axes, feats):
            sns.boxplot(data=clean, x="pass_status", y=col, ax=ax)
            ax.set_title(col)
            ax.set_xlabel("")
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
        "- **Ordinal** (Low < Medium < High, income, education, grades ...): 0, 1, 2 ...\n"
        "- **Binary** (Pass/Fail, Yes/No, education level): 0 / 1\n"
        f"- **One-hot** (no order): {', '.join(f'`{c}`' for c in log['nominal'])}\n"
        "- `Unknown` is encoded as **-1**\n"
        f"- `{ID_COL}` is dropped (an ID is not a feature)"
    )
    for w in enc_warnings:
        st.warning(w)
    if not enc_warnings:
        st.success("Every value was found in the mappings.")

    st.dataframe(encoded.head(100))
    st.write("Shape:", encoded.shape,
             "| Missing values:", int(encoded.isnull().sum().sum()),
             "| Non-numeric columns:", list(encoded.select_dtypes(exclude="number").columns))

    st.markdown("**Correlation matrix** (numeric + ordinal + binary features)")
    st.caption("`exam_score`, `performance_grade`, `performance_level`, `pass_status` and `questions_correct` "
               "are almost the same information (the result). Do not use them as features if one of them is the target.")
    dummy_cols = [c for c in encoded.columns if any(c.startswith(n + "_") for n in log["nominal"])]
    ordered = [c for c in list(ORDINAL_MAPS) + list(BINARY_MAPS) if c in encoded.columns]
    corr_df = encoded.drop(columns=dummy_cols).copy()
    corr_df[ordered] = corr_df[ordered].replace(-1, np.nan)   # 'Unknown' shouldn't distort the correlation
    fig, ax = plt.subplots(figsize=(18, 14))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.4, annot_kws={"size": 6}, ax=ax)
    fig.tight_layout()
    show(fig)

# ---- 5. Download -------------------------------------------------------------
with tab_out:
    st.subheader("Download the results")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Cleaned data (CSV)", to_csv_bytes(clean),
                       file_name="student_exam_cleaned.csv", mime="text/csv")
    d2.download_button("⬇️ Encoded data (CSV)", to_csv_bytes(encoded),
                       file_name="student_exam_encoded.csv", mime="text/csv")
