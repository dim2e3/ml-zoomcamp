"""Feature engineering shared by the notebook, train.py and predict.py."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "fraudulent"

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "country",
]
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
RAW_COLUMNS = TEXT_COLUMNS + ["location", "department", "salary_range"] + [
    c for c in CATEGORICAL_COLUMNS if c != "country"
] + BINARY_COLUMNS

NUMERIC_COLUMNS = BINARY_COLUMNS + [
    "has_salary",
    "has_department",
    "has_company_profile",
    "has_requirements",
    "has_benefits",
    "log_description_len",
    "log_company_profile_len",
    "n_urls",
    "n_emails",
    "n_phones",
]

_URL = re.compile(r"#URL_[0-9a-f]+#|https?://", re.IGNORECASE)
_EMAIL = re.compile(r"#EMAIL_[0-9a-f]+#|\b[\w.+-]+@[\w-]+\.\w+", re.IGNORECASE)
_PHONE = re.compile(r"#PHONE_[0-9a-f]+#", re.IGNORECASE)


def _blank(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw job-posting records into model features.

    Works on the raw CSV and on API payloads; missing columns are treated as empty.
    """
    df = df.copy()
    for col in RAW_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    text = {col: _blank(df[col]) for col in TEXT_COLUMNS}
    out = pd.DataFrame(index=df.index)

    out["text"] = (
        text["title"] + " " + text["company_profile"] + " " + text["description"]
        + " " + text["requirements"] + " " + text["benefits"]
    )

    location = _blank(df["location"])
    out["country"] = location.str.split(",").str[0].str.strip().replace("", "unknown")
    for col in CATEGORICAL_COLUMNS:
        if col == "country":
            continue
        out[col] = _blank(df[col]).replace("", "unknown")

    for col in BINARY_COLUMNS:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)

    out["has_salary"] = (_blank(df["salary_range"]) != "").astype(float)
    out["has_department"] = (_blank(df["department"]) != "").astype(float)
    out["has_company_profile"] = (text["company_profile"] != "").astype(float)
    out["has_requirements"] = (text["requirements"] != "").astype(float)
    out["has_benefits"] = (text["benefits"] != "").astype(float)
    out["log_description_len"] = np.log1p(text["description"].str.len())
    out["log_company_profile_len"] = np.log1p(text["company_profile"].str.len())
    out["n_urls"] = out["text"].str.count(_URL).astype(float)
    out["n_emails"] = out["text"].str.count(_EMAIL).astype(float)
    out["n_phones"] = out["text"].str.count(_PHONE).astype(float)
    return out


def build_preprocessor(max_text_features: int = 20000) -> Pipeline:
    """Raw records -> sparse matrix (TF-IDF text + one-hot categories + scaled numerics)."""
    columns = ColumnTransformer(
        [
            (
                "text",
                TfidfVectorizer(
                    max_features=max_text_features,
                    ngram_range=(1, 2),
                    min_df=3,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
                "text",
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10),
                CATEGORICAL_COLUMNS,
            ),
            ("num", StandardScaler(), NUMERIC_COLUMNS),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline([("prepare", FunctionTransformer(prepare)), ("columns", columns)])


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop(columns=["job_id"], errors="ignore")
