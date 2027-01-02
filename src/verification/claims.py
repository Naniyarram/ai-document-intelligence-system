"""Provider outputs contain local references only. The server owns source locations and scores."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, create_model, field_validator, model_validator

from src.evaluation.scoring import Rubric, Score
from src.generation.evidence import MAX_SECTIONS, MAX_SECTION_EVIDENCE, Citation, Schema, Source, Verdict


class EvidenceSelection(Schema):
    citations: list[Citation] = Field(max_length=24)


class Proposal(Schema):
    kind: Literal["finding", "comparison", "recommendation", "assessment"]
    statement: str = Field(min_length=1, max_length=350)
    evidence_ids: list[int] = Field(min_length=1, max_length=8)
    criterion: int = Field(ge=0, le=7)
    level: int = Field(ge=0, le=4)


class ClaimDraft(Schema):
    claims: list[Proposal] = Field(max_length=24)


class Assessment(Schema):
    statement: str = Field(min_length=1, max_length=350)
    evidence_ids: list[int] = Field(min_length=1, max_length=8)
    criterion: int = Field(ge=1, le=7)
    level: int = Field(ge=1, le=4)


class Contrast(Schema):
    statement: str = Field(max_length=350)
    evidence_ids: list[int] = Field(max_length=8)

    @model_validator(mode="after")
    def cited_or_absent(self):
        if bool(self.statement) != bool(self.evidence_ids):
            raise ValueError("A comparison requires both a statement and evidence.")
        return self


class AdditionalClaim(Schema):
    kind: Literal["finding", "recommendation"]
    statement: str = Field(min_length=1, max_length=350)
    evidence_ids: list[int] = Field(min_length=1, max_length=8)


class ScoredDraft(Schema):
    assessments: list[Assessment] = Field(max_length=21)
    comparison: Contrast
    additional: list[AdditionalClaim] = Field(max_length=2)

    def as_claims(self):
        items = [Proposal(kind="assessment", **a.model_dump()) for a in self.assessments]
        if self.comparison.statement:
            items.append(Proposal(kind="comparison", criterion=0, level=0, **self.comparison.model_dump()))
        items.extend(Proposal(criterion=0, level=0, **c.model_dump()) for c in self.additional)
        return ClaimDraft(claims=items)


Decision = Literal["supported", "unsupported", "insufficient_evidence", "contradicted"]


class SummaryDecision(Schema):
    claim_id: int = Field(ge=1)
    decision: Decision
    evidence_ids: list[int] = Field(max_length=9)


class AnswerReview(Verdict):
    decisions: list[SummaryDecision] = Field(max_length=25)


class VisualReview(AnswerReview):
    """Same evidence decisions, with additional checks for visual attributes."""


class EvidenceDecision(Schema):
    decision: Decision
    evidence_ids: list[int] = Field(max_length=MAX_SECTION_EVIDENCE)


class EvidenceSlots(Schema):
    """Required fields make the reference budget part of the provider's strict shape."""

    @field_validator("*", mode="before")
    @classmethod
    def integer_only(cls, value):
        # Literal[0, 1] would otherwise accept false and true.
        if type(value) is not int:
            raise ValueError("Expected an integer evidence ID.")
        return value

    @model_validator(mode="after")
    def validate_selection(self):
        seen = set()
        for _, ref in self:
            if ref and (ref in seen or 0 in seen):
                raise ValueError("Duplicate or misplaced evidence reference.")
            seen.add(ref)
        return self


class ReviewChoice(Schema):
    decision: Decision
    evidence_ids: EvidenceSlots

    @model_validator(mode="after")
    def check_support(self):
        if any(ref for _, ref in self.evidence_ids) != (self.decision == "supported"):
            raise ValueError("Evidence selection does not match the decision.")
        return self

    def selection(self):
        ids = [ref for _, ref in self.evidence_ids if ref != 0]
        return EvidenceDecision(decision=self.decision, evidence_ids=ids)


def summary_review_schema(items):
    """Use the same claim-local ID sets for the prompt, provider and decoder."""
    if len(items) > MAX_SECTIONS + 1 + 16:
        raise ValueError("Invalid overview claim count.")
    layout = []
    for i, item in enumerate(items, 1):
        refs = tuple(item["allowed_evidence_ids"])
        if (item["claim_id"] != f"claim_{i}" or not refs or len(refs) > MAX_SECTIONS * MAX_SECTION_EVIDENCE
                or any(type(ref) is not int or ref < 1 for ref in refs) or len(set(refs)) != len(refs)):
            raise ValueError("Invalid overview evidence scope.")
        limit = 1 if item["field"] == "value" else MAX_SECTION_EVIDENCE
        layout.append((refs, min(limit, len(refs))))
    return _review_schema(tuple(layout))


@lru_cache(maxsize=16)
def _review_schema(layout):
    # Cache only integer layouts. No source content, session IDs or claim text.
    fields = {}
    for i, (refs, count) in enumerate(layout, 1):
        allowed = Literal[(0, *refs)]
        slots = create_model(f"References{i}", __base__=EvidenceSlots,
                             **{f"ref_{j}": (allowed, ...) for j in range(1, count + 1)})
        decision = create_model(f"Decision{i}", __base__=ReviewChoice, evidence_ids=(slots, ...))
        fields[f"claim_{i}"] = (decision, ...)
    slots = create_model("ClaimDecisions", __base__=Schema, **fields)
    return create_model(
        "SummaryReview", __base__=Verdict, decisions=(slots, ...),
        release_scope=(Literal["full", "partial", "abstain", "withhold"], ...),
    )


class DecisionItem(Schema):
    claim_id: int = Field(ge=1)
    decision: Decision
    evidence_ids: list[int] = Field(max_length=8)


class ClaimReview(Schema):
    decisions: list[DecisionItem] = Field(min_length=1, max_length=6)


class Fact(Source):
    evidence_id: int
    alias: str
    passage: int


class Claim(Proposal):
    claim_id: int


class ReviewSummary(Schema):
    method: Literal["decimal", "semantic"]
    rejected: int = 0
    contradicted: int = 0
    unverified: int = 0
    missing_documents: list[str] = Field(default_factory=list)


class Comparison(Schema):
    status: Literal["supported", "partial", "insufficient"]
    task_type: Literal["comparison", "evaluation"]
    answer: str
    explanation: str
    values: list[str] = Field(default_factory=list)
    sources: list[Fact]
    claims: list[Claim] = Field(default_factory=list)
    verification: ReviewSummary
    rubric: Rubric | None = None
    scores: list[Score] = Field(default_factory=list)
