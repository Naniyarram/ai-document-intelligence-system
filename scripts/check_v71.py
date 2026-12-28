"""Run inside the pinned intelligence image. Only synthetic documents are used."""

import argparse
import json

from scripts.check_intelligence import catalog, run, verify_scan_and_chart
from scripts.check_user_documents import journey, pdf_bytes, structured_resume, verify_source
from scripts.upload_samples import examples
from src.evaluation.scoring import Criterion, Rubric
from src.generation.evidence import answer, passages
from src.generation.model_pair import GROQ, InferenceError
from src.session_documents import Workspace, resources
from src.verification.claims import EvidenceSelection
from src.verification.totals import compare_totals
from src.verification.validator import bind_facts


def invoices_offline():
    workspace = Workspace()
    try:
        names = ["invoice.pdf", "other.txt"]
        workspace.upload(names[0], "application/pdf", dict(examples())["pdf"])
        workspace.upload(names[1], "text/plain", b"Invoice number: ABC-121\nTotal: 53219.00")
        rows = passages(workspace, names, "Compare both invoice totals. Give both exact amounts.")
        # Exercise the verifier with known fixture line locations. No model responses.
        selection = EvidenceSelection(
            citations=[
                {"passage": i, "quote": line.strip()}
                for i, row in enumerate(rows, 1)
                for line in row["formatted"].splitlines()
                if line.strip().startswith("Total:")
            ]
        )
        facts = bind_facts(selection, rows, names)
        originals = {
            alias: [c.text for c in workspace.all_chunks[name]] for alias, name in zip("AB", names)
        }
        result = compare_totals(facts, originals)
        assert result.values == ["84200.00", "53219.00"] and "A > B" in result.answer
        for source in result.sources:
            verify_source(workspace, source)
        print("CHECK Invoice retrieval, citations and decimal ordering passed")
    finally:
        workspace.clear()


def verify_resume_result(workspace, names, result, receipts):
    # Only enum counts and numerical coverage may leave the container.
    stats = result.verification
    comparisons = [c for c in result.claims if c.kind == "comparison"]
    report = {
        "status": result.status,
        "comparisons": len(comparisons),
        "coverage": [s.coverage for s in result.scores],
        "missing_documents": len(stats.missing_documents),
        "rejected": stats.rejected,
        "contradicted": stats.contradicted,
        "unverified": stats.unverified,
    }
    for receipt in receipts:
        for key in ("proposed", "eligible", "decisions"):
            if key in receipt:
                report[key] = receipt[key]
    print("CHECK Resume review", json.dumps(report), flush=True)
    if not comparisons:
        raise InferenceError("No verified cross-document comparison. Ranks withheld.")
    if result.status != "supported":
        raise InferenceError("Incomplete evidence or review. Ranks withheld.")
    if len(result.scores) != 2 or not all(s.coverage == 100 and s.rank for s in result.scores):
        raise InferenceError("Incomplete rubric coverage or ranking.")
    if {f.document for f in result.sources} != set(names):
        raise InferenceError("Source coverage mismatch.")
    for source in result.sources:
        verify_source(workspace, source)
    if [r["schema"] for r in receipts] != ["EvidenceSelection", "ScoredDraft", "ClaimReview"]:
        raise InferenceError("Unexpected resume validation stages.")
    if not all(
        r["requested"] == r["returned"] == GROQ
        and r["http"] == 200
        and r["validated"]
        and r["finish"] == "stop"
        for r in receipts
    ):
        raise InferenceError("Invalid resume validation receipt.")
    print("CHECK Resume comparison, reviewed assessments, citations and scoring passed")


def resumes(live=False):
    workspace = Workspace()
    receipts = []
    try:
        docs = [
            (
                "profile-a.pdf",
                "Data Engineer",
                "Built SQL pipelines and deployed Python services on Azure.",
            ),
            (
                "profile-b.pdf",
                "Data Analyst",
                "Created SQL reports and automated Python analysis in Tableau.",
            ),
        ]
        names = []
        for name, role, text in docs:
            workspace.upload(name, "application/pdf", pdf_bytes([(role, text)]))
            names.append(name)
        question = "Compare their SQL experience for an analytics role. Cite both profiles."
        rows = passages(workspace, names, question, broad=True)
        assert all(any(r["document"] == n and "SQL" in r["text"] for r in rows) for n in names)
        print("CHECK Two resume PDFs indexed and retrieved independently")
        if live:
            rubric = Rubric(target="Analytics", criteria=[Criterion(name="Applied SQL", weight=100)])
            result = answer(workspace, names, question, receipts, rubric=rubric)
            verify_resume_result(workspace, names, result, receipts)
    finally:
        workspace.clear()


def regression():
    """Exercise the remaining single-document cases without rerunning comparisons."""
    workspace = Workspace()
    try:
        verify_scan_and_chart(workspace, dict(examples()), [])
    finally:
        workspace.clear()
        resources.cleanup()
    structured_resume(resources, live=True)
    journey(resources, live=True)


def check(mode):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    try:
        if mode == "offline":
            invoices_offline()
            resumes()
        elif mode in ("invoices", "resumes", "regression", "summary", "remaining", "experience", "pending", "unsupported", "final"):
            catalog()
            if mode == "invoices":
                run(live=True, comparison_only=True)
            elif mode == "resumes":
                resumes(live=True)
            elif mode == "summary":
                structured_resume(resources, live=True)
            elif mode == "remaining":
                journey(resources, live=True)
            elif mode == "experience":
                journey(resources, live=True, summary_only=True)
            elif mode == "unsupported":
                journey(resources, live=True, unsupported_only=True)
            elif mode == "final":
                journey(resources, live=True, last_batch_only=True)
            elif mode == "pending":
                journey(resources, live=True, after_experience=True)
            else:
                regression()
        else:
            raise ValueError("Unknown validation mode")
    finally:
        resources.cleanup()
        assert not resources.sessions and not resources.pending
        assert resources.encoder is None or not resources.encoder.get_collection_names()
        print("CHECK Session cleanup passed")
    print("CHECK COMPLETE V7.1", mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Use synthetic files only (default).")
    parser.parse_args()
    try:
        check("offline")
    except InferenceError as exc:
        raise SystemExit(str(exc)) from None
