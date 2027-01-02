"""Document and comparison questions share attribution, review and consent controls."""

from functools import partial
import logging
import os
import unicodedata

import streamlit as st
from src.evaluation.scoring import Criterion, Rubric
from src.verification.claims import Comparison
from src.generation.evidence import ReviewedAnswer, ReviewedOverview, answer, normalize
from src.generation.model_pair import InferenceError
from src.ingestion.guarded import InvalidUpload
from src.session_documents import exclusive


def show_receipts(receipts):
    if receipts:
        with st.expander("Technical diagnostics"):
            _render_receipts(receipts)


def _render_receipts(receipts):
    for r in receipts:
        status = "schema validated"
        if not r.get("validated"):
            status = f"invalid output ({r['field']}, {r['reason']})"
        elif r.get("grounded") is False:
            status = "rejected by citation check"
            if r.get("field") == "citations" and r.get("reason") in {
                "unknown passage ID", "quote belongs to a different passage",
                "quote is not a verbatim excerpt", "missing citation for a selected document",
                "partial numeric quote", "duplicate excerpt ID", "unknown excerpt ID",
                "inline citation outside excerpt_ids",
            }:
                status += f" ({r['reason']})"
            if r.get("field") == "line" and "section" in r:
                status += f" (section {r['section']}, {r['numeric_issue']}, {r['location']})"
        elif "review" in r and not all(r["review"].values()):
            status = "rejected by evidence review"
        if r["schema"] == "SummaryReview":
            status += " · keyed review v2"
        if r["schema"] == "SummaryReview" and "review" in r:
            failed = [key for key in ("grounded", "addresses_question", "covers_documents")
                      if not r["review"][key]]
            counts = r.get("decisions", {})
            details = [f"{key}={counts[key]}" for key in (
                "supported", "unsupported", "contradicted", "insufficient_evidence"
            ) if key in counts]
            status += " · " + ", ".join(failed + details + [r["release_scope"]])
        if r.get("value_position"):
            status += f" (value {r['value_position']}, {r['reason']})"
        if r.get("finish"):
            status += f" · finish={r['finish']}"
        for field in ("prompt_tokens", "completion_tokens"):
            if type(r.get(field)) is int:
                status += f" · {field}={r[field]}"
        st.text(f"{r['provider']} · {r['requested']} · HTTP {r['http']} · {r['schema']} {status}")


RUBRICS = {
    "Generative AI engineer": """15 Python and software engineering
15 Machine learning
20 LLM applications
20 Retrieval and vector search
15 Cloud deployment
10 MLOps and monitoring
5 Multimodal processing""",
    "Research quality": """30 Methodology
30 Evidence quality
25 Reproducibility
15 Limitations""",
    "Report quality": """40 Evidence
35 Clarity
25 Actionable recommendations""",
    "Custom": "",
}


def parse_rubric(target, text):
    criteria = []
    for line in text.splitlines():
        if line.strip():
            weight, name = line.split(maxsplit=1)
            criteria.append(Criterion(weight=int(weight), name=name))
    return Rubric(target=target, criteria=criteria)


def display_comparison(result):
    review = result.verification
    if result.status != "supported":
        st.warning(
            "Partial analysis" if result.status == "partial" else "Insufficient verified evidence"
        )
    if review.unverified or review.rejected or review.contradicted:
        st.text(
            f"Withheld · {review.unverified} unverified, {review.rejected} unsupported, "
            f"{review.contradicted} contradicted"
        )
    if review.missing_documents:
        st.text("Missing evidence · " + ", ".join(review.missing_documents))
    if result.scores:
        st.subheader("Evidence scores")
        st.text(result.rubric.target)
        st.table(
            [
                {
                    "Document": s.document,
                    "Coverage": f"{s.coverage}%",
                    "Score / 100": "—" if s.points is None else str(s.points),
                    "Rank": str(s.rank or "—"),
                    "Missing criteria": ", ".join(s.missing) or "—",
                }
                for s in result.scores
            ]
        )
        st.caption(
            "Ratings describe evidence in the selected passages. Review the sources before making decisions."
        )
    with st.expander("Verified result JSON"):
        st.json(result.model_dump(mode="json"))


def cited(text, refs):
    return text + (" [" + ", ".join(f"E{i}" for i in refs) + "]" if refs else "")


def display(question, result):
    st.text(question)
    if isinstance(result, Comparison):
        display_comparison(result)
    elif isinstance(result, ReviewedOverview) and result.status == "partial":
        st.warning("Partial summary. Some claims could not be verified. Only independently supported sections are shown.")
    else:
        st.badge("Source matched" if result.sources else "Insufficient evidence")
    st.subheader("Answer")
    if isinstance(result, ReviewedAnswer):
        for line, refs in zip(result.answer.splitlines(), result.section_sources, strict=True):
            st.text(cited(line, refs))
    else:
        st.text(result.answer)
    if result.explanation and result.explanation.strip() != result.answer.strip():
        if isinstance(result, ReviewedAnswer):
            with st.expander("Evidence notes"):
                st.text(cited(result.explanation, result.explanation_sources))
        else:
            st.text(result.explanation)
    remaining = {}
    for i, value in enumerate(result.values):
        if value not in result.answer and value not in result.explanation:
            refs = result.value_sources[i] if isinstance(result, ReviewedAnswer) else []
            remaining.setdefault(value, []).extend(refs)
    if remaining:
        st.caption("Extracted values")
        for value, refs in remaining.items():
            st.text(cited(value, dict.fromkeys(refs)))
    if isinstance(result, ReviewedAnswer) and len(result.claims) > len(result.section_sources) + len(result.values) + 1:
        with st.expander("Claim citations"):
            for claim in result.claims:
                st.text(cited(claim.text, claim.sources))
    for i, source in enumerate(result.sources, 1):
        label = f"E{source.evidence_id} · {source.alias} · " if isinstance(result, Comparison) else ""
        if isinstance(result, ReviewedAnswer):
            label = f"E{i} · "
        st.text(f"{label}{source.document} · Page {source.page}")
        if not source.document.lower().endswith(".pdf"):
            st.caption("Page numbers refer to logical sections, slides or image frames.")
        if source.layer:
            st.caption({"native": "Document text", "table": "Extracted table", "ocr": "OCR",
                        "vision": "Visual interpretation"}.get(source.layer, "Document"))
        if source.visual:
            st.caption("Includes machine-read visual evidence. Check the original.")
        st.text(source.quote)


def value_matches(value, text):
    """Diagnostic comparisons only. Citation eligibility uses the original strict rules."""
    if not value:
        return "empty"
    if value in text:
        return "exact"
    if value.casefold() in text.casefold():
        return "case only"
    if unicodedata.normalize("NFKC", value).casefold() in unicodedata.normalize("NFKC", text).casefold():
        return "compatibility form"
    return "absent"


def inspect_value(pipe, value, rows, citations):
    """Local opt-in only. Never store a rejected string in receipts or session history."""
    uid = rows[0]["document_id"]
    name = rows[0]["document"]
    with exclusive():
        if pipe.collection_ids.get(name) != uid:
            return
        chunks = list(pipe.all_chunks[name])
    value = normalize(value)
    selected = {r["chunk_index"]: i for i, r in enumerate(rows, 1)}
    cited = {c.passage for c in citations}
    with st.expander("Private inspection of rejected value"):
        st.caption("Unverified model output. Keep this panel private.")
        st.text(value)
        for chunk in chunks:
            passage = selected.get(chunk.chunk_index)
            match = value_matches(value, normalize(chunk.text))
            if passage is None and match == "absent":
                continue
            st.text(f"Page {chunk.page_number + 1} · chunk {chunk.chunk_index} · "
                    f"{chunk.metadata.get('layer', 'native')} · passage {passage or 'not retrieved'} · "
                    f"cited={passage in cited} · {match}")


def ask(pipe, name, mode):
    state = st.session_state
    fixed_question = os.getenv("DOCAI_SUMMARY_QUESTION")
    if fixed_question:
        st.info("Single summary diagnostic. For your own questions, start --documents.")
        if mode != "qa":
            return
        st.text(fixed_question)
        if os.getenv("DOCAI_SUMMARY_STARTED") == "1":
            saved = state.results.get((mode, (pipe.collection_ids[name],), None))
            if saved:
                display(*saved[:2])
                show_receipts(saved[2])
            st.info("This diagnostic has used its one submission.")
            return
    if os.getenv("DOCAI_SYNTHETIC_CHECK") == "1":
        st.info("Synthetic check only. Use the two supplied profiles, SQL question and custom rubric. "
                "For other questions, start a document session instead.")
    names = [name]
    if not fixed_question and mode == "qa" and len(pipe.collection_ids) > 1 and st.checkbox("Compare selected documents"):
        names = st.multiselect("Documents", list(pipe.collection_ids), default=list(pipe.collection_ids))
        if len(names) < 2:
            st.info("Choose at least two documents.")
            return
    for index, source in enumerate(names):
        st.text(f"{chr(65 + index)} · {source}")
        if getattr(pipe, "indexed_documents", {}).get(source, {}).get("visual_skipped"):
            st.warning("Embedded text and tables only. Images and charts were not analyzed.")
    preset = None
    if len(names) > 1 and st.checkbox("Score against a rubric"):
        preset = st.selectbox("Rubric", list(RUBRICS))
        st.caption(
            "Evidence levels from 1 to 4 reflect a mention, applied example, outcome or repeated outcomes. "
            "Only complete evidence earns an overall score. Use job-relevant criteria for role comparisons."
        )
    key = (mode, tuple(pipe.collection_ids[n] for n in names), preset)
    with st.form(f"question-{mode}-{'-'.join(key[1])}", clear_on_submit=False):
        if preset:
            target = st.text_input(
                "Evaluation target", value=preset if preset != "Custom" else "", max_chars=120
            )
            weights = st.text_area(
                "One weight and criterion per line, up to seven. Weights must total 100.",
                value=RUBRICS[preset],
                max_chars=500,
            )
        question = fixed_question or st.text_input("Question", max_chars=320)
        if preset:
            st.caption("The target and criteria are also sent to Groq.")
        consent = st.checkbox(
            "Send this question and relevant passages to Groq for drafting and review. Use only non-sensitive material."
        )
        submit = st.form_submit_button("Run fixed summary" if fixed_question else "Ask document", type="primary")
    if submit:
        if not question.strip():
            st.warning("Enter a question first.")
            return
        if not consent:
            st.warning("Confirm external processing to ask a question.")
            return
        state.results.pop(key, None)
        try:
            rubric = parse_rubric(target, weights) if preset else None
        except ValueError:
            st.warning(
                "Enter a target and 1–7 distinct criteria with positive integer weights totaling 100."
            )
            return
        receipts = []
        try:
            with st.spinner("Retrieving passages, drafting an answer and checking the evidence…"):
                options = {}
                if len(names) == 1 and os.getenv("DOCAI_LOCAL_INSPECT_VALUE") == "1":
                    options["inspect_value"] = partial(inspect_value, pipe)
                result = answer(pipe, names, question, receipts, rubric=rubric, **options)
            state.results[key] = (question, result, receipts)
        except (InferenceError, InvalidUpload) as exc:
            st.error(str(exc))
        except Exception as exc:
            # Do not record exception messages, raw traces, user text or provider payloads.
            stages = {
                "passages": "context preparation",
                "search": "retrieval",
                "ask_model": "model request",
                "bind_facts": "citation matching",
                "review_claims": "claim review",
                "validated": "answer validation",
            }
            stage = "answer processing"
            tb = exc.__traceback__
            while tb:
                function = tb.tb_frame.f_code.co_name
                stage = stages.get(function, stage)
                tb = tb.tb_next
            logging.getLogger(__name__).error(
                "Answer withheld stage=%s documents=%d receipts=%d error=%s",
                stage, len(names), len(receipts), type(exc).__name__,
            )
            st.error(f"Processing stopped during {stage}. No answer released.")
        if key not in state.results:
            show_receipts(receipts)
        if fixed_question and os.getenv("DOCAI_SUMMARY_STARTED") == "1" and key in state.results:
            st.rerun()
    if key in state.results:
        q, result, receipts = state.results[key]
        display(q, result)
        show_receipts(receipts)


def render_qa(pipe, name):
    st.title("Ask a question")
    ask(pipe, name, "qa")


def render_extract(pipe, name):
    with st.expander("Ask about clauses, entities or deadlines"):
        ask(pipe, name, "extract")
