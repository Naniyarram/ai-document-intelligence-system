"""Provider outputs contain local references only. The server owns source locations and scores."""

from typing import Literal

from pydantic import Field, model_validator

from src.evaluation.scoring import Rubric, Score
from src.generation.evidence import Citation, Schema, Source, Verdict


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


class SummaryReview(Verdict):
    decisions: list[SummaryDecision]


class VisualReview(SummaryReview):
    """Visual answers require the same evidence links and global checks as summaries."""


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
