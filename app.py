import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Data Preprocessing Studio", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

st.title("📊 Data Preprocessing Studio")
st.write("Upload a CSV file, explore it, clean missing/invalid values, encode categorical columns, visualize the results, and download the processed data.")

# Columns and mappings follow the supplied Task 2 notebook.
ORDINAL_MAPS = {
    "class_participation": {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "study_consistency": {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "revision_frequency": {"Rarely": 0, "Weekly": 1, "Daily": 2, "Unknown": -1},
    "notes_quality": {"Poor": 0, "Average": 1, "Excellent": 2, "Unknown": -1},
    "sleep_quality": {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3, "Unknown": -1},
    "motivation_level": {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "educational_app_usage": {"Low": 0, "Moderate": 1, "High": 2, "Unknown": -1},
    "exam_difficulty": {"Easy": 0, "Medium": 1, "Hard": 2, "Unknown": -1},
    "performance_level": {"Low": 0, "Medium": 1, "High": 2, "Unknown": -1},
    "performance_grade": {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4, "Unknown": -1},
}
BINARY_MAPS = {
    "pass_status": {"Fail": 0, "Pass": 1, "Unknown": -1},
    "internet_access": {"No": 0, "Yes": 1, "Unknown": -1},
}
NOMINAL_COLS = [
    "gender", "education_level", "school_type", "urban_rural",
    "study_environment", "study_method", "break_frequency",
    "device_availability", "family_income", "parent_education"
]
CAT_COLS = [
    "gender", "education_level", "school_type", "family_income",
    "parent_education", "urban_rural", "class_participation",
    "study_consistency", "study_environment", "study_method",
    "revision_frequency", "notes_quality", "sleep_quality",
    "break_frequency", "motivation_level", "internet_access",
    "device_availability", "educational_app_usage", "exam_difficulty",
    "performance_grade", "pass_status", "performance_level"
]

def clean_data(data: pd.DataFrame):
    df = data.copy()
    log = []

    # Remove duplicate rows (the notebook checks duplicates; here we apply the removal).
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        df = df.drop_duplicates().copy()
    log.append(f"Removed {duplicate_count:,} duplicate rows.")

    # Text normalization for common missing-value spellings.
    missing_tokens = ["", " ", "missing", "Missing", "NA", "N/A", "null", "NULL"]
    for col in df.columns:
        if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].replace(missing_tokens, np.nan)

    # Notebook-specific treatment of columns.
    if "parent_education" in df.columns:
        df["parent_education"] = df["parent_education"].fillna("Unknown")
        log.append("parent_education: missing values replaced with 'Unknown'.")

    for col in ["previous_gpa", "attendance_percentage", "sleep_hours", "time_management_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "previous_gpa" in df.columns:
        n = int(df["previous_gpa"].isna().sum())
        df["previous_gpa"] = df["previous_gpa"].fillna(df["previous_gpa"].median())
        log.append(f"previous_gpa: converted to numeric and filled {n:,} missing/invalid values with the median.")

    if "attendance_percentage" in df.columns:
        invalid = int((df["attendance_percentage"] > 100).sum())
        df.loc[df["attendance_percentage"] > 100, "attendance_percentage"] = np.nan
        n = int(df["attendance_percentage"].isna().sum())
        df["attendance_percentage"] = df["attendance_percentage"].fillna(df["attendance_percentage"].median())
        log.append(f"attendance_percentage: {invalid:,} values above 100 treated as invalid; {n:,} missing/invalid values filled with the median.")

    if "notes_quality" in df.columns:
        df["notes_quality"] = df["notes_quality"].replace(r"^\\s*missing\\s*$", "Unknown", regex=True)
        df["notes_quality"] = df["notes_quality"].fillna("Unknown")
        log.append("notes_quality: missing values replaced with 'Unknown'.")

    if "sleep_hours" in df.columns:
        invalid = int((df["sleep_hours"] > 24).sum())
        df.loc[df["sleep_hours"] > 24, "sleep_hours"] = np.nan
        n = int(df["sleep_hours"].isna().sum())
        df["sleep_hours"] = df["sleep_hours"].fillna(df["sleep_hours"].median())
        log.append(f"sleep_hours: {invalid:,} values above 24 treated as invalid; {n:,} missing/invalid values filled with the median.")

    for col in ["sleep_quality", "device_availability"]:
        if col in df.columns:
            df[col] = df[col].replace(r"^\\s*missing\\s*$", np.nan, regex=True).fillna("Unknown")
            log.append(f"{col}: missing values replaced with 'Unknown'.")

    if "time_management_score" in df.columns:
        n = int(df["time_management_score"].isna().sum())
        df["time_management_score"] = df["time_management_score"].fillna(df["time_management_score"].median())
        log.append(f"time_management_score: converted to numeric and filled {n:,} missing/invalid values with the median.")

    # Remaining missing values: median for numeric columns, Unknown for categorical/text columns.
    for col in df.columns:
        n = int(df[col].isna().sum())
        if n == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median = df[col].median()
            if pd.notna(median):
                df[col] = df[col].fillna(median)
            else:
                df[col] = df[col].fillna(0)
            method = "median (or 0 if no median exists)"
        else:
            df[col] = df[col].fillna("Unknown")
            method = "'Unknown'"
        log.append(f"{col}: remaining {n:,} missing values filled using {method}.")

    return df, log

def encode_data(data: pd.DataFrame):
    encoded = data.copy()
    log = []

    # Standardize category text before applying mappings.
    available_cat_cols = [c for c in CAT_COLS if c in encoded.columns]
    for col in available_cat_cols:
        encoded[col] = encoded[col].astype("string").str.strip().str.title()
        encoded[col] = encoded[col].replace(
            ["Missing", "Unknown_Category", "<NA>", "<N/A>"], "Unknown"
        )

    for col, mapping in ORDINAL_MAPS.items():
        if col in encoded.columns:
            encoded[col] = encoded[col].map(mapping)
            log.append(f"{col}: Ordinal Encoding")

    if "pass_status" in encoded.columns:
        encoded["pass_status"] = encoded["pass_status"].map(BINARY_MAPS["pass_status"])
        log.append("pass_status: Binary Encoding")

    if "internet_access" in encoded.columns:
        # Accept the numeric/string variants used in the notebook.
        encoded["internet_access"] = encoded["internet_access"].replace(
            {"1": "Yes", "0": "No", "Y": "Yes", "N": "No", 1: "Yes", 0: "No"}
        )
        encoded["internet_access"] = encoded["internet_access"].map(BINARY_MAPS["internet_access"])
        log.append("internet_access: Binary Encoding")

    nominal = [c for c in NOMINAL_COLS if c in encoded.columns]
    if nominal:
        encoded = pd.get_dummies(encoded, columns=nominal, drop_first=True, dtype=int)
        log.append("One-Hot Encoding applied to: " + ", ".join(nominal))

    return encoded, log

def missing_summary(df):
    result = df.isna().sum().rename("Missing values").to_frame()
    result["Missing %"] = (result["Missing values"] / max(len(df), 1) * 100).round(2)
    return result.sort_values("Missing values", ascending=False)

uploaded = st.file_uploader("Upload your dataset (CSV)", type=["csv"])
if uploaded is None:
    st.info("Please upload the CSV dataset to start. The app is designed for the Student Exam Performance & Success dataset, but it also handles other CSV files.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded, low_memory=False)
except Exception as exc:
    st.error(f"Could not read this CSV file: {exc}")
    st.stop()

st.success("Dataset loaded successfully.")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{raw_df.shape[0]:,}")
c2.metric("Columns", f"{raw_df.shape[1]:,}")
c3.metric("Duplicate rows", f"{raw_df.duplicated().sum():,}")

tabs = st.tabs(["1. Explore", "2. Clean Data", "3. Encode Categories", "4. Visualization", "5. Download"])

with tabs[0]:
    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(100), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Data types and non-null counts**")
        info_df = pd.DataFrame({
            "Column": raw_df.columns,
            "Non-null": raw_df.notna().sum().values,
            "Data type": raw_df.dtypes.astype(str).values
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Descriptive statistics**")
        st.dataframe(raw_df.describe(include="all").T, use_container_width=True)
    st.markdown("**Missing values before cleaning**")
    st.dataframe(missing_summary(raw_df), use_container_width=True)

with tabs[1]:
    st.subheader("Data Cleaning & Missing Values")
    if st.button("Run Data Cleaning", type="primary", key="clean_btn"):
        cleaned, cleaning_log = clean_data(raw_df)
        st.session_state["cleaned_df"] = cleaned
        st.session_state["cleaning_log"] = cleaning_log
    if "cleaned_df" in st.session_state:
        cleaned = st.session_state["cleaned_df"]
        st.success("Data cleaning completed.")
        for item in st.session_state["cleaning_log"]:
            st.write("• " + item)
        a, b, c = st.columns(3)
        a.metric("Rows after cleaning", f"{len(cleaned):,}")
        b.metric("Remaining missing cells", f"{int(cleaned.isna().sum().sum()):,}")
        c.metric("Duplicates remaining", f"{int(cleaned.duplicated().sum()):,}")
        st.markdown("**Missing values after cleaning**")
        st.dataframe(missing_summary(cleaned), use_container_width=True)
        st.markdown("**Cleaned data preview**")
        st.dataframe(cleaned.head(100), use_container_width=True)
    else:
        st.warning("Click 'Run Data Cleaning' to create the cleaned dataset.")

with tabs[2]:
    st.subheader("Categorical Data Encoding")
    if "cleaned_df" not in st.session_state:
        st.warning("Run Data Cleaning first.")
    else:
        if st.button("Run Categorical Encoding", type="primary", key="encode_btn"):
            encoded, encoding_log = encode_data(st.session_state["cleaned_df"])
            st.session_state["encoded_df"] = encoded
            st.session_state["encoding_log"] = encoding_log
        if "encoded_df" in st.session_state:
            for item in st.session_state["encoding_log"]:
                st.write("• " + item)
            st.metric("Encoded dataset columns", st.session_state["encoded_df"].shape[1])
            st.dataframe(st.session_state["encoded_df"].head(100), use_container_width=True)
            st.markdown("**Encoded data types**")
            dtype_counts = st.session_state["encoded_df"].dtypes.astype(str).value_counts().rename_axis("Data type").to_frame("Columns")
            st.dataframe(dtype_counts, use_container_width=True)
        else:
            st.info("Click 'Run Categorical Encoding' to encode the cleaned data.")

with tabs[3]:
    st.subheader("Data Visualization")
    st.caption("Charts are generated from the uploaded data and, when available, the cleaned/encoded data.")
    data_for_charts = st.session_state.get("cleaned_df", raw_df)
    numeric_cols = data_for_charts.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = data_for_charts.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    st.markdown("**Missing values by column (before cleaning)**")
    missing_before = raw_df.isna().sum().sort_values(ascending=False)
    missing_before = missing_before[missing_before > 0]
    if len(missing_before):
        fig, ax = plt.subplots(figsize=(10, 4))
        missing_before.plot(kind="bar", ax=ax)
        ax.set_ylabel("Missing count")
        ax.set_xlabel("Column")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No native NaN values found in the uploaded file.")

    if numeric_cols:
        selected_num = st.selectbox("Choose a numeric column", numeric_cols)
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(data_for_charts[selected_num].dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution of {selected_num}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if categorical_cols:
        selected_cat = st.selectbox("Choose a categorical column", categorical_cols)
        counts = data_for_charts[selected_cat].astype(str).value_counts().head(15)
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(x=counts.values, y=counts.index, ax=ax)
        ax.set_xlabel("Count")
        ax.set_ylabel(selected_cat)
        ax.set_title(f"Top categories in {selected_cat}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if len(numeric_cols) >= 2:
        st.markdown("**Correlation heatmap**")
        corr = data_for_charts[numeric_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if "cleaned_df" in st.session_state:
        st.markdown("**Missing values after cleaning**")
        missing_after = st.session_state["cleaned_df"].isna().sum().sort_values(ascending=False)
        missing_after = missing_after[missing_after > 0]
        if len(missing_after):
            fig, ax = plt.subplots(figsize=(10, 4))
            missing_after.plot(kind="bar", ax=ax)
            ax.set_ylabel("Missing count")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("No missing values remain after cleaning.")

with tabs[4]:
    st.subheader("Download Processed Dataset")
    choice = st.radio("Choose which dataset to download", ["Cleaned data", "Encoded data"], horizontal=True)
    target = st.session_state.get("cleaned_df") if choice == "Cleaned data" else st.session_state.get("encoded_df")
    if target is None:
        st.warning("Run the corresponding preprocessing step first.")
    else:
        buffer = io.BytesIO()
        target.to_csv(buffer, index=False, encoding="utf-8-sig")
        st.download_button(
            label=f"⬇️ Download {choice.lower()} as CSV",
            data=buffer.getvalue(),
            file_name="cleaned_data.csv" if choice == "Cleaned data" else "encoded_data.csv",
            mime="text/csv"
        )
        st.write(f"Ready to download: **{target.shape[0]:,} rows × {target.shape[1]:,} columns**.")
