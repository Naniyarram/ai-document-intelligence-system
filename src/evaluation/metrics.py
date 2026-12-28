import math
import re


def tokens(text):
    return set(re.findall(r"[\w-]+", text.lower()))


def scores(found, expected):
    hits = len(found & expected)
    return {
        "precision": hits / max(1, len(found)),
        "recall": hits / max(1, len(expected)),
        "f1": 2 * hits / max(1, len(found) + len(expected)),
    }


def measure(ranked, relevant, answer, gold, citations, context, k):
    relevant = set(relevant)
    abstained = not answer or "does not provide enough information" in answer.lower()
    result = {"abstention_accuracy": int(abstained == (not gold))}
    if relevant:
        positions = [ranked.index(x) for x in relevant if x in ranked[:k]]
        dcg = sum(1 / math.log2(i + 2) for i in positions)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
        result.update(
            recall_at_k=len(positions) / len(relevant),
            mrr=1 / (1 + min(positions)) if positions else 0,
            ndcg_at_k=dcg / ideal,
            relevance_f1=scores(tokens(answer), tokens(gold))["f1"],
            citation_precision=scores(set(citations), relevant)["precision"],
        )
        if not abstained:
            result["faithfulness_token_support"] = scores(
                tokens(answer), tokens(context)
            )["precision"]
    return result


def extraction_metrics(records):
    """Rows contain expected and validated flat fields. None marks invalid output."""
    if not records:
        return None

    def fields(index):
        return {
            (i, k, str(v))
            for i, pair in enumerate(records)
            for k, v in (pair[index] or {}).items()
            if v is not None
        }

    return dict(
        **scores(fields(1), fields(0)),
        invalid_rate=sum(pred is None for _, pred in records) / len(records),
    )
