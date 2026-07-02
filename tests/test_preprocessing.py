"""
Tests for the data preprocessing pipeline (master_profile construction,
missing-value handling, numeric coercion).

These tests don't require the embedding model — they exercise pure pandas logic.
"""
import numpy as np
import pandas as pd
import pytest

import main


def _make_raw_df(**overrides):
    """Build a minimal candidate DataFrame with optional overrides."""
    base = {
        "skills": ["Python, FastAPI"],
        "role_titles": ["Backend Engineer"],
        "project_descriptions": ["Built a billing service."],
        "years_of_experience": [5],
        "number_of_projects": [4],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_preprocess_builds_master_profile():
    """master_profile should concatenate the three text fields with labels."""
    df = _make_raw_df()
    out = main.preprocess_candidates(df)
    mp = out.loc[0, "master_profile"]
    assert "Role titles: Backend Engineer" in mp
    assert "Skills: Python, FastAPI" in mp
    assert "Project descriptions: Built a billing service" in mp


def test_preprocess_handles_missing_text():
    """NaN text fields should be replaced with empty strings (not 'nan')."""
    df = _make_raw_df(
        skills=[None],
        role_titles=["Backend Engineer"],
        project_descriptions=[None],
    )
    out = main.preprocess_candidates(df)
    mp = out.loc[0, "master_profile"]
    assert "nan" not in mp.lower(), f"master_profile should not contain 'nan': {mp}"


def test_preprocess_coerces_numeric_strings():
    """Numeric columns passed as strings should be coerced to float."""
    df = _make_raw_df(
        years_of_experience=["7"],
        number_of_projects=["3"],
    )
    out = main.preprocess_candidates(df)
    assert out.loc[0, "years_of_experience"] == 7.0
    assert out.loc[0, "number_of_projects"] == 3.0


def test_preprocess_fills_invalid_numeric_with_zero():
    """Unparseable numeric strings should become 0.0 (via errors='coerce' + fillna)."""
    df = _make_raw_df(
        years_of_experience=["not-a-number"],
        number_of_projects=["also-bad"],
    )
    out = main.preprocess_candidates(df)
    assert out.loc[0, "years_of_experience"] == 0.0
    assert out.loc[0, "number_of_projects"] == 0.0


def test_preprocess_synthesizes_name_if_missing():
    """If the dataset has no `name` column, candidate_NNN should be synthesized."""
    df = _make_raw_df()
    assert "name" not in df.columns
    out = main.preprocess_candidates(df)
    assert "name" in out.columns
    assert out.loc[0, "name"] == "Candidate_001"


def test_preprocess_preserves_existing_name():
    """If `name` is already present, it should be preserved."""
    df = _make_raw_df()
    df["name"] = ["Alice Ace"]
    out = main.preprocess_candidates(df)
    assert out.loc[0, "name"] == "Alice Ace"


def test_preprocess_strips_whitespace():
    """Trailing whitespace in text fields should be stripped."""
    df = _make_raw_df(skills=["  Python, FastAPI  "])
    out = main.preprocess_candidates(df)
    assert out.loc[0, "skills"] == "Python, FastAPI"


def test_preprocess_handles_multiple_rows():
    """Preprocessing should work on multi-row DataFrames."""
    df = pd.DataFrame({
        "skills": ["Python", "Java", "Go"],
        "role_titles": ["BE", "BE", "BE"],
        "project_descriptions": ["p1", "p2", "p3"],
        "years_of_experience": [1, 3, 5],
        "number_of_projects": [1, 2, 3],
    })
    out = main.preprocess_candidates(df)
    assert len(out) == 3
    assert all(out["master_profile"].str.len() > 0)
