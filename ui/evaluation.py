import json
from hashlib import sha256
from pathlib import Path

import streamlit as st

from config import Config, _get_int
from src.providers import provider
from src.telemetry import summary
from ui.components import label, remote_enabled, table

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts/evaluation"


def operations():
    st.subheader("Processing performance")
    st.caption(
        "Across workspaces on this store · last 2,000 events per process file. Times are in milliseconds."
    )
    st.button("Refresh metrics", icon=":material/refresh:")
    rows = summary()
    if not rows:
        st.info(
            "No events yet. Process a document or ask a question to record timings."
        )
        return
    table(
        [
            {
                "Stage": label(r["stage"]),
                "Model": r["model"],
                "Calls": r["count"],
                "Median (ms)": r["p50_ms"],
                "P95 (ms)": r["p95_ms"],
                "Failures": r["failures"],
                "Rate limits": r["limited"],
            }
            for r in rows
        ]
    )
    usage = [r for r in rows if r["stage"] == "provider"]
    if usage:
        st.subheader("Provider usage")
        st.caption(
            "Totals include only reported tokens and priced requests. A dash means no usage or price was recorded."
        )
        table(
            [
                {
                    "Model": r["model"],
                    "Input tokens": r["input_tokens"] or None,
                    "Output tokens": r["output_tokens"] or None,
                    "Priced calls": r["priced_calls"],
                    "Estimated USD": r["estimated_usd"],
                }
                for r in usage
            ]
        )


def benchmark(report):
    results = report["results"]
    st.subheader(f"Local retrieval · {report['fusion'].upper()}")
    st.caption(
        f"{len(results)} synthetic cases · top {report['k']} · {report['embedding']} · {report['latency_ms']:.2f} ms mean query time"
    )
    table(
        [
            {"Metric": label(k), "Score": round(v, 4)}
            for k, v in report["metrics"].items()
        ]
    )
    st.caption(
        "Token support measures word overlap. It cannot establish factual accuracy."
    )
    st.markdown("**Field extraction**")
    table([{label(k): round(v, 4) for k, v in report["extraction"].items()}])
    with st.expander("Inspect a test case"):
        row = st.selectbox("Case", results, format_func=lambda r: label(r["case"]))
        dataset = ROOT / "evaluation/cases.json"
        if (
            dataset.exists()
            and sha256(dataset.read_bytes()).hexdigest() == report["dataset"]
        ):
            case = next(
                c
                for c in json.loads(dataset.read_text())["cases"]
                if c[0] == row["case"]
            )
            st.text(case[1])
            st.caption("Expected answer")
            st.text(case[3] or "Abstain")
        st.caption("Recorded answer")
        st.text(row["answer"])
        st.json(row)
    with st.expander("Run configuration"):
        st.json(
            {
                k: v
                for k, v in report.items()
                if k not in ("results", "metrics", "extraction")
            }
        )


def historical(report):
    st.subheader("Historical agreement evaluation")
    st.caption(
        f"{report['evaluation_timestamp']} · {report['llm_model']} · {report['num_questions']} questions · "
        f"{report['llm_answers_succeeded']} succeeded · {report['llm_answers_failed']} failed"
    )
    st.write(
        "Retrieval hits use section keywords. This run uses a different dataset and scoring method from the local benchmark."
    )
    table(
        [{"Metric": label(k), "Score": v} for k, v in report["tier1_aggregate"].items()]
    )
    judge = report.get("tier2_ragas", {})
    if judge.get("status") == "completed":
        st.json(judge)
    else:
        st.caption("No completed judge evaluation in this report.")
    with st.expander("Inspect questions and retrieved context"):
        results = report["per_question_results"]
        table(
            [
                {
                    "Question": r["question"],
                    "Key fact recall": r.get("key_fact_recall"),
                    "Retrieval hit": r.get("retrieval_recall_hit"),
                }
                for r in results
            ]
        )
        row = st.selectbox("Question", results, format_func=lambda r: r["question"])
        for field in ("ground_truth", "reference_section", "answer"):
            st.caption(label(field))
            st.text(row.get(field) or "Unavailable")
        st.json(row, expanded=False)
    with st.expander("Metric methodology"):
        for description in report["metric_methodology"].values():
            st.text(description)


def reports():
    paths = sorted(REPORTS.glob("local-v1-*.json"), reverse=True)
    paths.extend(REPORTS.glob("rag_evaluation_results.json"))
    paths.extend(sorted(REPORTS.glob("provider-*.json"), reverse=True))
    if not paths:
        st.info("No reports found. Run python -m scripts.benchmark to create one.")
        return
    path = st.selectbox("Saved report", paths, format_func=lambda p: p.name)
    try:
        data = path.read_bytes()
        report = json.loads(data)
        if path.name.startswith("local"):
            benchmark(report)
        elif path.name.startswith("provider"):
            st.subheader("Provider check")
            st.caption(
                "Single synthetic fixture. A failed request has no accuracy score."
            )
            st.json(report)
        else:
            historical(report)
        st.download_button("Download report", data, path.name, "application/json")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(
            "This report is unavailable or incomplete. Choose another saved run."
        )


def render_evaluation():
    st.title("Evaluation and monitoring")
    view = st.radio(
        "View",
        ["Saved evaluations", "System activity", "Pipeline"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if view == "Saved evaluations":
        reports()
    elif view == "System activity":
        operations()
    else:
        st.subheader("Pipeline configuration")
        st.write(
            "Files are parsed into pages. Visual pages can use approved vision inference or local OCR. The index combines vector search and BM25 before optional reranking and answer generation."
        )
        st.caption(
            "Configured providers and limits. Availability depends on credentials and service quotas."
        )
        table(
            [
                {
                    "Purpose": role,
                    "Provider": provider(vision).name,
                    "Model": provider(vision).model,
                    "Configured for external calls": remote_enabled(vision),
                }
                for role, vision in [("Answers", False), ("Vision", True)]
            ]
        )
        st.text(
            f"External vision limit · {_get_int('VISION_PAGE_LIMIT', 5, minimum=0) if remote_enabled(True) else 0} pages per document"
        )
        pipe = st.session_state.pipeline
        if pipe._embedder:
            st.text(f"Embedding implementation · {type(pipe.embedder.model).__name__}")
        table(
            [
                {
                    "Chunk size": Config.CHUNK_SIZE,
                    "Overlap": Config.CHUNK_OVERLAP,
                    "BM25 candidates": Config.BM25_TOP_K,
                    "Dense candidates": Config.DENSE_TOP_K,
                    "Final passages": Config.RERANKER_TOP_K,
                }
            ]
        )
