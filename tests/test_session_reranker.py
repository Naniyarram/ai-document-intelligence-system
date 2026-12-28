"""Keep the session's relative relevance cutoff independent of model defaults."""

from types import SimpleNamespace

import pytest

from src import session_documents
from src.generation.evidence import select_context
from src.ingestion.guarded import InvalidUpload


@pytest.mark.parametrize("attribute", ["activation_fn", "default_activation_function"])
@pytest.mark.parametrize("default", ["identity", "sigmoid"])
def test_session_uses_one_sigmoid(monkeypatch, attribute, default):
    import sentence_transformers as st
    import torch

    class Ranker:
        def __init__(self):
            setattr(self, attribute, torch.nn.Identity() if default == "identity" else torch.nn.Sigmoid())

        def predict(self, logits):
            return getattr(self, attribute)(logits)

    ranker = Ranker()
    monkeypatch.setattr(st, "CrossEncoder", Ranker)
    monkeypatch.setattr(session_documents, "MemoryEmbedder", lambda: SimpleNamespace(model=st.SentenceTransformer()))
    monkeypatch.setattr(session_documents, "HybridRetriever", lambda *_: SimpleNamespace(reranker=ranker))
    pool = session_documents.Resources()
    pool.models()
    # The four logged scores for the methods question, followed by an unrelated weak hit.
    logits = torch.tensor([-9.8849697, -10.5932541, -10.7266216, -11.2539902, -20.0])
    scores = pool.reranker.predict(logits)
    assert torch.allclose(scores, torch.sigmoid(logits))
    hits = [dict(page=page, reranker_score=score) for page, score in zip([4, 1, 3, 2, 5], scores.tolist())]
    assert [r["page"] for r in select_context(hits, "How were observations collected?", 9)] == [4, 1, 3, 2]
    assert select_context(hits, "How were observations collected?", 2) == hits[:2]
    assert torch.allclose(pool.reranker.predict(torch.tensor([1.5, 0.4, -5.])),
                          torch.tensor([0.8175745, 0.59868765, 0.00669285]))


@pytest.mark.parametrize("scores", [(-1.0, -2.0), (0.8, -0.1), (1.2, 0.5), (0.8, float("nan"))])
def test_focused_context_rejects_unscaled_scores(scores):
    with pytest.raises(InvalidUpload, match="score"):
        select_context([dict(reranker_score=s) for s in scores], "Which method?", 9)
