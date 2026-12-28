"""Compare page rankings on synthetic documents without invoking a generation model."""

from collections import defaultdict
from statistics import mean

from config import Config
from scripts.check_user_documents import fixtures, pdf_bytes
from src.generation.evidence import passages
from src.retrieval.hybrid_retriever import HybridRetriever
from src.session_documents import Workspace, resources


def corpus():
    files, _ = fixtures()
    yield "resume.pdf", files["resume.pdf"], [
        ("Where did the candidate study?", 2),
        ("Which technical skills are listed?", 1),
        ("What was the performance improvement?", 1),
        ("What search project did the applicant build?", 2),
    ]
    yield "notes.pdf", files["notes.pdf"], [("Where will the volunteers meet?", 1)]
    yield "research.pdf", files["research.pdf"], [
        ("How were observations collected?", 2),
        ("What weather event interrupted the study?", 4),
        ("Did the study prove causality?", 4),
        ("What did the afternoon readings show?", 3),
    ]
    yield "plan.md", files["plan.md"], [("Where is the workshop held?", 2)]
    pages = [
        ("Annual operations report", "This review covers the transit network and station operations."),
        ("Attendance", "Ridership increased most on the eastern route during school holidays."),
        ("Operations", "Service was interrupted by a landslide north of Barlow."),
        ("Complaints", "Most rider complaints concerned inaccurate departure boards."),
        ("Staffing", "Station managers completed emergency first aid training."),
        ("Operating costs", "Diesel prices accounted for most of the budget overrun."),
        ("Planned improvements", "A new lift will connect the two platforms at Ash Street."),
        ("Inspections", "The western bridge was closed after engineers identified corrosion."),
        ("Procurement", "Alder Works won the tender for replacement gates."),
        ("Schedule", "Weekend departures will run every fifteen minutes from June."),
        ("Audit", "Ticket sales were reconciled with receipts from vending machines."),
        ("Environmental impact", "Battery buses reduced emissions in the town centre."),
    ]
    yield "operations.pdf", pdf_bytes(pages), [
        ("Which route had the biggest gain in ridership?", 2),
        ("What disrupted service near Barlow?", 3),
        ("What did passengers complain about?", 4),
        ("What did managers learn?", 5),
        ("Why was spending higher than planned?", 6),
        ("What is being installed at Ash Street?", 7),
        ("Why was the bridge shut?", 8),
        ("Who supplies the new gates?", 9),
        ("How often will trains run on weekends?", 10),
        ("How were sales audited?", 11),
        ("What reduced emissions?", 12),
    ]


def evaluate(pool=resources):
    ranks = defaultdict(list)
    for name, data, questions in corpus():
        workspace = Workspace(pool)
        try:
            workspace.upload(name, "", data)
            uid = workspace.collection_ids[name]
            engine = HybridRetriever(workspace.embedder, workspace.all_chunks[name], reranker=pool.reranker)
            for query, gold in questions:
                sparse = engine._bm25_search(query, Config.BM25_TOP_K)
                dense = engine.embedder.dense_search(query, uid, top_k=Config.DENSE_TOP_K)
                fused = sorted(engine._rrf(sparse, dense), key=lambda r: r["score"], reverse=True)
                ranked = engine._rerank(query, fused, len(fused))
                for stage, hits in [("BM25", sparse), ("dense", dense), ("RRF", fused), ("reranked", ranked)]:
                    assert all(h["metadata"]["source_file"] == uid for h in hits)
                    ranks[stage].append(([h["metadata"]["page_number"] + 1 for h in hits], gold))
                if ranked[0]["metadata"]["page_number"] + 1 != gold:
                    print("Miss at rank 1:", name, "query", questions.index((query, gold)) + 1,
                          "target", gold, "rank", ranks["reranked"][-1][0].index(gold) + 1
                          if gold in ranks["reranked"][-1][0] else "absent")
                context = passages(workspace, [name], query)
                assert all(row["document_id"] == uid for row in context)
                pages = [row["page"] for row in context]
                if gold not in pages or ranked[0]["metadata"]["page_number"] + 1 != gold:
                    print("CHECK context", name, "query", questions.index((query, gold)) + 1,
                          "target", gold, "selected", pages)
                ranks["context"].append((pages, gold))
        finally:
            workspace.clear()
    print("One labelled page per query. Queries:", len(ranks["context"]))
    for stage, rows in ranks.items():
        first = mean(gold in pages[:1] for pages, gold in rows)
        three = mean(gold in pages[:3] for pages, gold in rows)
        mrr = mean(1 / (pages.index(gold) + 1) if gold in pages else 0 for pages, gold in rows)
        print(f"{stage:10} hit@1={first:.3f} hit@3={three:.3f} MRR={mrr:.3f}")
    ctx = ranks["context"]
    relevant = sum(gold in pages for pages, gold in ctx)
    print(f"Context retained {relevant}/{len(ctx)} target pages in {sum(len(p) for p, _ in ctx)} passages.")
    assert relevant == len(ctx), "A labelled page was excluded from the final context."

    workspace = Workspace(pool)
    try:
        sections = [(f"Study site {i}", f"The observation for this site was reported under code SITE-{i:02d}.")
                    for i in range(1, 16)]
        workspace.upload("field.pdf", "", pdf_bytes(sections))
        rows = passages(workspace, ["field.pdf"], "Provide the structured summary for the provided document?")
        pages = {row["page"] for row in rows}
        print(f"Summary coverage {len(pages)}/15 pages.")
        assert pages == set(range(1, 16))
        assert any(r["page"] == 9 for r in passages(workspace, ["field.pdf"], "What does SITE-09 identify?"))
    finally:
        workspace.clear()


if __name__ == "__main__":
    evaluate()
