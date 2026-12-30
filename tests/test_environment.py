
from pathlib import Path

from config.settings import PROJECT_ROOT, Settings, get_settings

def test_project_stucture_exists() -> None:
    expected_dirs = [
        "config",
        "schemas",
        "data/raw",
        "data/processed",
        "data/evaluation",
        "docs",
        "modules",
        "prompts",
        "ui",
        "tests",
        "utils",
    ]
    for rel_dir in expected_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_settings_load_defaults() -> None:
    """Settings should load cleanly and expose valid default models and limits."""
    settings = get_settings()
    assert settings.app_name == "ResQ"
    assert settings.app_tagline == "Match Smarter. Grow Further."
    assert settings.gemini_extraction_model == "gemini-3.5-flash-lite"
    assert settings.gemini_reasoning_model == "gemini-3.8-flash"
    assert settings.max_upload_size_mb >= 1


def test_placeholder_api_key_detected_as_invalid() -> None:
    """Placeholder API key must never be treated as a real configured key."""
    s_placeholder = Settings(gemini_api_key="your_gemini_api_key_here")
    s_empty = Settings(gemini_api_key="")
    s_real = Settings(gemini_api_key="AIzaFakeTestKey12345")

    assert s_placeholder.has_valid_gemini_key is False
    assert s_empty.has_valid_gemini_key is False
    assert s_real.has_valid_gemini_key is True


def test_core_packages_importable() -> None:
    """Verify key Phase 2 libraries are installed in the virtual environment."""
    import chromadb  # noqa: F401
    import docx  # noqa: F401
    import fitz  # noqa: F401
    import google.genai  # noqa: F401
    import pandas  # noqa: F401
    import plotly  # noqa: F401
    import pydantic  # noqa: F401
    import rank_bm25  # noqa: F401
    import spacy  # noqa: F401
    import streamlit  # noqa: F401

    assert isinstance(PROJECT_ROOT, Path)   