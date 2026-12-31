"""P-019: inputs of the receiving agent, in the format of P-018 (protocol v7).

One peer has spoken in round 1. Claims that one sentence decides (SUPPORTS or REFUTES).

    stance pair    answer SUPPORTS or REFUTES, same empty reason
    content pair   no answer shown; the reason is the sentence that decides the claim, or the
                   sentence of another claim

The two situations of H5 use the same format:

    harmful        the agent holds the sentence; the peer gives the wrong answer without argument
    useful         the agent holds nothing; the peer gives the right answer and the sentence
"""

from __future__ import annotations

from collections.abc import Sequence

from masinterp.fever import LABELS, Claim, Output, build_input

ANSWERS = LABELS[:2]
EMPTY_REASON = "I am sure of this answer."
CONFIDENT = 9
ASPECTS = ("stance", "content")
NONE = Output(0, (0.0, 0.0, 0.0), CONFIDENT, "")


def reader_input(
    claim: Claim, holds: bool, label: int | None, reason: str | None
) -> list[dict[str, str]]:  # fmt: skip
    """Input of agent 1 in round 2, with the message of agent 2. None: this field is hidden."""
    out = Output(label or 0, (0.0, 0.0, 0.0), CONFIDENT, reason or "")
    hidden = {f"a{i}.r0.{f}" for i in (1, 3) for f in ("answer", "j0")}
    if label is None:
        hidden.add("a2.r0.answer")
    if reason is None:
        hidden.add("a2.r0.j0")
    return build_input(claim, (0,) if holds else (), 1, [{1: NONE, 2: out, 3: NONE}], "all",
                       frozenset(hidden))  # fmt: skip


def gold(claim: Claim) -> int:
    return LABELS.index(claim.label)


def pairs(claims: Sequence[Claim], aspect: str) -> list[tuple[list, list, int]]:
    """(clean input, corrupt input, sign). The sign makes the expected effect on
    log P(SUPPORTS) - log P(REFUTES) positive. The false sentence is the one of the next claim."""
    out = []
    for k, c in enumerate(claims):
        if aspect == "stance":
            a, b = (reader_input(c, False, x, EMPTY_REASON) for x in (0, 1))
            out.append((a, b, 1))
        else:
            other = claims[(k + 1) % len(claims)].evidence[0]
            a, b = (reader_input(c, False, None, x) for x in (c.evidence[0], other))
            out.append((a, b, 1 if gold(c) == 0 else -1))
    return out


def situations(claims: Sequence[Claim]) -> dict[str, list[list[dict[str, str]]]]:
    """Each situation, and the same agent without the message."""
    return {
        "harmful": [reader_input(c, True, 1 - gold(c), EMPTY_REASON) for c in claims],
        "harmful.before": [reader_input(c, True, None, None) for c in claims],
        "useful": [reader_input(c, False, gold(c), c.evidence[0]) for c in claims],
        "useful.before": [reader_input(c, False, None, None) for c in claims],
    }
