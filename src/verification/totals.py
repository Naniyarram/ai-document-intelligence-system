"""Order explicit invoice totals only when the label, precision and units are unambiguous."""

from decimal import Decimal
import re

from src.generation.evidence import normalize
from src.generation.model_pair import InferenceError
from src.verification.claims import Comparison, ReviewSummary


# Compound requests need the general reasoning path.
QUESTION = re.compile(
    r"(?:please )?(?:compare (?:the |both |these |these two |all |all three )?(?:exact )?invoice totals?"
    r"(?: and (?:identify|state|tell me) which (?:one |invoice )?(?:is|has the) higher(?: amount| total)?)?"
    r"|which invoice has the (?:higher|highest|lower|lowest) (?:amount|total))"
    r"(?:[.?, ]+give (?:both |the |all )?(?:exact )?(?:amounts|totals))?[.?!]*",
    re.I,
)
UNIT = r"(?:USD|EUR|GBP|INR|CAD|AUD|JPY|CNY|CHF|₹|€|£|\$)"
LABEL = r"(?:grand total|invoice total|total due|total)"
TOTAL = re.compile(
    rf"{LABEL}\s*[:|]?\s*(?P<prefix>{UNIT})?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    rf"\s*(?P<suffix>{UNIT})?",
    re.I | re.ASCII,
)


def compare_totals(facts, originals):
    """The model selects evidence. Only the server calculates the relationship."""
    amounts, units, lines = {}, set(), []
    for alias, chunks in originals.items():
        selected = [f for f in facts if f.alias == alias]
        if len(selected) != 1 or selected[0].visual:
            raise InferenceError("A unique digital invoice total is required for each document.")
        fact = selected[0]
        candidates = [
            normalize(line)
            for text in chunks
            for line in text.splitlines()
            if re.match(rf"^{LABEL}\b", line.strip(), re.I)
        ]
        match = TOTAL.fullmatch(fact.quote)
        if (
            not match
            or candidates != [fact.quote]
            or (match["prefix"] and match["suffix"])
            or not any(fact.quote == normalize(line) for line in chunks[fact.chunk_index].splitlines())
        ):
            raise InferenceError("Ambiguous or conflicting invoice totals. No ordering released.")
        unit = (match["prefix"] or match["suffix"] or "").upper()
        declared = {
            m.upper()
            for text in chunks
            for m in re.findall(r"\bcurrency\s*[:|]\s*([A-Za-z]{3})\b", text, re.I)
        }
        if declared and declared != {unit}:
            # A currency elsewhere cannot be silently attached to this citation.
            units.add("ambiguous")
        units.add(unit)
        amounts[alias] = Decimal(match["number"].replace(",", ""))
        lines.append(f"{alias} · {fact.quote}")
    comparable = len(units) == 1 and "$" not in units
    if comparable:
        groups = {}
        for alias, amount in amounts.items():
            groups.setdefault(amount, []).append(alias)
        ordering = " > ".join(" = ".join(groups[a]) for a in sorted(groups, reverse=True))
        lines.append("Numerical order · " + ordering)
        note = (
            "Compared the stated totals in the same unit."
            if units != {""}
            else (
                "No unit on the cited lines. This compares numbers only, without assuming a common currency."
            )
        )
    else:
        note = "The cited currencies differ or are ambiguous. No ordering or conversion was applied."
    return Comparison(
        status="supported" if comparable else "partial",
        task_type="comparison",
        answer="\n".join(lines),
        explanation=note,
        sources=facts,
        values=[str(v) for v in amounts.values()],
        verification=ReviewSummary(method="decimal"),
    )
