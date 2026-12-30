"""Smoke and helper tests for the redesigned ResQ SaaS UI layer."""

from __future__ import annotations

from ui.icons import logo_svg, lucide_icon
from ui.state import (
    detect_resume_soft_skills,
    sha256_bytes,
    split_tech_and_other_skills,
    verify_dataset_integrity,
)


def test_ui_modules_import_cleanly() -> None:
    """All UI modules must import without syntax or circular-import errors."""
    import ui.components  # noqa: F401
    import ui.dashboard  # noqa: F401
    import ui.matching_results  # noqa: F401
    import ui.recommendations  # noqa: F401
    import ui.resume_analysis  # noqa: F401
    import ui.shell  # noqa: F401
    import ui.styles  # noqa: F401


def test_brand_icons_and_sha256_verification() -> None:
    svg = logo_svg(size=32)
    assert "<svg" in svg
    assert "#B7F34D" in svg

    icon = lucide_icon("target", size=18)
    assert "<svg" in icon

    digest = sha256_bytes(b"resq-check")
    assert len(digest) == 64

    rows = verify_dataset_integrity()
    assert len(rows) == 5
    assert all(r["Status"] == "Verified" for r in rows)


def test_soft_skill_detection_and_splitting() -> None:
    sample_text = "Collaborated with cross-functional stakeholders and presented findings clearly."
    soft = detect_resume_soft_skills(sample_text)
    assert "Collaboration" in soft
    assert "Stakeholder Management" in soft

    tech, other = split_tech_and_other_skills(["Python", "Communication", "Docker"])
    assert tech == ["Python", "Docker"]
    assert other == ["Communication"]
