from __future__ import annotations

import pytest

from masinterp.analysis import style


def test_tint_endpoints() -> None:
    assert style.tint("#0072B2", 1.0) == "#0072B2"
    assert style.tint("#0072B2", 0.0) == "#FFFFFF"


def test_tints_used_in_diagrams() -> None:
    # values documented in docs/figures.md
    assert style.tint(style.AGENT_COLORS[0], style.TINT_BOX) == "#DBEBF4"
    assert style.tint(style.AGENT_COLORS[0], style.TINT_NODE) == "#B2D5E8"


def test_agent_color_is_one_based() -> None:
    assert style.agent_color(1) == style.AGENT_COLORS[0]
    assert style.agent_color(3, text=True) == style.AGENT_TEXT_COLORS[2]
    with pytest.raises(ValueError):
        style.agent_color(0)


def test_tint_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        style.tint("#12345", 0.5)
    with pytest.raises(ValueError):
        style.tint("#123456", 1.5)
