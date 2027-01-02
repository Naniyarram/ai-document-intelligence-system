"""Score documented evidence only. Missing criteria carry uncertainty, never a zero rating."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Criterion(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=60)
    weight: int = Field(ge=1, le=100)


class Rubric(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    target: str = Field(min_length=1, max_length=120)
    criteria: list[Criterion] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def valid_weights(self):
        if sum(c.weight for c in self.criteria) != 100:
            raise ValueError("Weights must add up to 100.")
        if len({c.name.casefold() for c in self.criteria}) != len(self.criteria):
            raise ValueError("Use distinct criteria.")
        return self


class Score(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    document: str
    coverage: int
    points: float | None
    rank: int | None = None
    missing: list[str]
    claim_ids: list[int]


def score_documents(rubric, aliases, assessments):
    """Use integer quarter-points so ties and ranks are exact."""
    ratings = {}
    for alias, criterion, level, claim_id in assessments:
        key = alias, criterion
        if (
            alias not in aliases
            or type(criterion) is not int
            or not 1 <= criterion <= len(rubric.criteria)
            or type(level) is not int
            or not 1 <= level <= 4
            or key in ratings
        ):
            raise ValueError("Invalid or duplicate rating.")
        ratings[key] = level, claim_id

    scores = []
    for alias in aliases:
        missing, citations = [], []
        coverage = quarters = 0
        for i, criterion in enumerate(rubric.criteria, 1):
            rating = ratings.get((alias, i))
            if rating is None:
                missing.append(criterion.name)
                continue
            level, claim_id = rating
            quarters += criterion.weight * level
            coverage += criterion.weight
            citations.append(claim_id)
        scores.append(
            Score(
                document=alias,
                coverage=coverage,
                missing=missing,
                points=None if missing else quarters / 4,
                claim_ids=citations,
            )
        )
    if all(s.points is not None for s in scores):
        for score in scores:
            score.rank = 1 + sum(other.points > score.points for other in scores)
    return scores
