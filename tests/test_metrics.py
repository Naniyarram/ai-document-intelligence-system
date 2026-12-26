from src.evaluation.metrics import measure, scores


def test_partial_and_duplicate_hits():
    result = measure(["x", "a", "a"], ["a", "b"], "one", "one", ["a"], "one two", 3)
    assert result["recall_at_k"] == result["mrr"] == 0.5
    assert 0 < result["ndcg_at_k"] < 1
    assert result["citation_precision"] == 1
    assert scores({"x", "y"}, {"y", "z"})["f1"] == 0.5


def test_negative():
    assert measure([], [], "", "", [], "", 3) == {"abstention_accuracy": 1}


def test_invalid_extraction():
    from src.evaluation.metrics import extraction_metrics

    result = extraction_metrics([({"id": 1}, {"id": 1}), ({"id": 2}, None)])
    assert result["invalid_rate"] == result["recall"] == 0.5
    assert result["precision"] == 1


def test_rrf_rewards_agreement():
    from src.retrieval.hybrid_retriever import HybridRetriever

    def hit(name):
        return {"metadata": {"source_file": name, "page_number": 0, "chunk_index": 1}}

    hits = HybridRetriever._rrf([hit("a"), hit("b")], [hit("b"), hit("c")])
    assert len(hits) == 3
    assert max(hits, key=lambda h: h["score"])["metadata"]["source_file"] == "b"
