"""Offline exercises of the upload, retrieval, transport and verification boundaries."""
import io
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from streamlit.web import cli

from scripts import browser_v71
from scripts.check_user_documents import pdf_bytes
from src.generation import evidence, model_pair
from src.ingestion.guarded import InvalidUpload
from src.session_documents import Resources, Workspace


QUESTION = "Compare the two resumes comprehensively. Analyze and compare."
SCREEN = "Compare the two resume comprehensively. Analyze and compare?"
TOPICS = ("Skills", "Experience", "Projects", "Education", "Role evidence")
DATA = (
    ("Python", "Built ETL jobs", "River dashboard", "Computing diploma", "Deployed data pipelines"),
    ("R programming", "Evaluated experiments", "Field trial", "Statistics degree", "Analyzed trial results"),
    ("SQL", "Managed warehouses", "Catalog search", "Database degree", "Tuned analytics queries"),
)


class Index:
    """Return the same hits each time to detect accidental mutation of indexed IDs."""
    def __init__(self):
        self.hits = {}

    def index(self, chunks, uid):
        self.hits[uid] = [dict(text=c.text, metadata=c.to_metadata_dict(), score=.9) for c in chunks]
        return len(chunks)

    def dense_search(self, query, collection_name, top_k):
        return self.hits[collection_name][:top_k]


@pytest.fixture(scope="module")
def docs():
    pool = Resources()
    index = Index()
    pool.models = lambda: index
    pool.discard = lambda uid: index.hits.pop(uid)
    pool.reranker = SimpleNamespace(predict=lambda pairs: [.9] + [.01] * (len(pairs) - 1))
    session = Workspace(pool)
    for i, values in enumerate(DATA):
        session.upload(f"profile-{i}.pdf", "application/pdf", pdf_bytes(list(zip(TOPICS, values))))
    yield session
    session.clear()
    assert not pool.sessions and not index.hits


@pytest.fixture
def transport(monkeypatch):
    calls = []
    queue = []
    monkeypatch.setenv("GROQ_API_KEY", "offline-only")
    monkeypatch.setattr(model_pair, "limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *a, **kw: None)

    def respond(client, request, **kwargs):
        body = json.loads(request.content)
        spec = body["response_format"]["json_schema"]
        assert spec["strict"]
        payload = json.loads(body["messages"][-1]["content"])
        assert "profile-" not in str(payload)
        calls.append((spec["name"], payload))
        reply = queue.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if not isinstance(reply, str):
            reply = json.dumps(reply)
        return httpx.Response(200, json={
            "model": model_pair.GROQ,
            "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
        })

    monkeypatch.setattr(httpx.Client, "send", respond)
    return calls, queue


def sequence(count):
    citations, claims, decisions = [], [], []
    for page, topic in enumerate(TOPICS):
        ids = []
        lines = []
        for doc in range(count):
            line = DATA[doc][page]
            citations.append(dict(passage=doc * len(TOPICS) + page + 1, quote=line))
            ids.append(len(citations))
            lines.append(chr(65 + doc) + ": " + line)
        claims.append(dict(kind="comparison", statement=topic + " — " + ", ".join(lines),
                           evidence_ids=ids, criterion=0, level=0))
        decisions.append(dict(claim_id=page + 1, evidence_ids=ids, decision="supported"))
    return dict(citations=citations), dict(claims=claims), dict(decisions=decisions[::-1])


@pytest.mark.parametrize("count,question", [(2, QUESTION), (2, SCREEN), (3, "Compare all resumes comprehensively.")])
def test_comparison_repeated_with_overlapping_page_and_chunk_ids(docs, transport, count, question):
    calls, queue = transport
    names = list(docs.collection_ids)[:count]
    for _ in range(2):
        queue.extend(sequence(count))
        result = evidence.answer(docs, names, question, [])
        assert [name for name, _ in calls[-3:]] == ["EvidenceSelection", "ClaimDraft", "ClaimReview"]
        assert calls[-1][1]["passages"] == calls[-3][1]["passages"]
        assert len(result.sources) == len(TOPICS) * count
        assert result.status == "supported" and len(result.claims) == len(TOPICS)
        for page, claim in enumerate(result.claims):
            assert TOPICS[page] in result.answer
            assert len(claim.evidence_ids) == count
            for doc, eid in enumerate(claim.evidence_ids):
                source = result.sources[eid - 1]
                assert source.document == names[doc] and source.alias == chr(65 + doc)
                assert source.document_id == docs.collection_ids[names[doc]]
                assert (source.page, source.chunk_index) == (page + 1, page)
                assert source.quote == DATA[doc][page] and source.quote in claim.statement
                assert source.quote in docs.all_chunks[source.document][source.chunk_index].text
        for uid, hits in docs.embedder.hits.items():
            assert all(h["metadata"]["source_file"] == uid for h in hits)


def focused_review(*references):
    return dict(grounded=True, covers_documents=True, addresses_question=True, decisions=[
        dict(claim_id=i, decision="supported", evidence_ids=refs)
        for i, refs in enumerate(references, 1)
    ])


def test_one_document_uses_draft_and_claim_review(docs, transport):
    calls, queue = transport
    queue.extend([{"answers": [dict(answer="Python", explanation="Listed skill.", values=["Python"],
                                    citations=[dict(passage=1, quote="Python")])]},
                  focused_review([1], [1], [1])])
    result = evidence.answer(docs, ["profile-0.pdf"], "Which skill?", [])
    assert result.answer == "Python" and result.sources[0].page == 1
    assert [stage for stage, _ in calls] == ["Draft", "AnswerReview"]


@pytest.mark.parametrize("issue", ["empty", "one-sided", "unknown", "short", "swapped", "malformed", "http"])
def test_bad_selection_stops_before_drafting(docs, transport, issue):
    calls, queue = transport
    sel = dict(passage=1, quote="Python")
    queue.append({
        "empty": dict(citations=[]), "one-sided": dict(citations=[sel, sel]),
        "unknown": dict(citations=[dict(sel, passage=99)]),
        "short": dict(citations=[dict(passage=6, quote="R")]),
        "swapped": dict(citations=[dict(sel, passage=6)]),
        "malformed": '{"citations":[], "citations":[]}',
        "http": httpx.Response(503, json={"error": {"message": "sensitive"}}),
    }[issue])
    if issue in ("empty", "one-sided"):
        result = evidence.answer(docs, list(docs.collection_ids)[:2], QUESTION, [])
        assert result.status == "insufficient" and not result.sources and not result.claims
    else:
        with pytest.raises(model_pair.InferenceError) as caught:
            evidence.answer(docs, list(docs.collection_ids)[:2], QUESTION, [])
        assert "sensitive" not in str(caught.value)
    assert len(calls) == 1


def test_unsupported_claim_is_removed_with_its_sources(docs, transport):
    _, queue = transport
    selection, draft, review = sequence(2)
    selection["citations"].insert(1, selection["citations"][0])
    review["decisions"][0]["decision"] = "unsupported"
    queue.extend([selection, draft, review])
    result = evidence.answer(docs, list(docs.collection_ids)[:2], QUESTION, [])
    assert result.status == "partial" and len(result.claims) == 4
    assert TOPICS[-1] not in result.answer and len(result.sources) == 8


def test_wrong_id_and_blank_document_do_not_reach_provider(docs, monkeypatch, transport):
    first, second = list(docs.collection_ids)[:2]
    with pytest.raises(InvalidUpload):
        Workspace().upload("blank.pdf", "application/pdf", pdf_bytes([(" ", " ")]))
    monkeypatch.setitem(docs.collection_ids, second, docs.collection_ids[first])
    with pytest.raises(InvalidUpload, match="distinct"):
        evidence.answer(docs, [first, second], QUESTION, [])
    assert not transport[0]


def test_synthetic_mode_denies_non_fixture_before_send(docs, transport, monkeypatch):
    calls, _ = transport
    monkeypatch.setattr(cli, "main", lambda: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO("offline-only\n"))
    monkeypatch.setattr(sys, "argv", ["-c", "streamlit", "run", "app.py"])
    monkeypatch.setenv("DOCAI_SYNTHETIC_CHECK", "0")
    exec(browser_v71.SYNTHETIC, {})
    with pytest.raises(model_pair.InferenceError, match="Synthetic test restriction"):
        evidence.answer(docs, list(docs.collection_ids)[:2], QUESTION, [])
    assert not calls


def test_document_mode_uses_packaged_command_without_test_filter(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("temporary-secret\n"))
    monkeypatch.setattr(sys, "argv", ["-c", "streamlit", "run", "app.py"])
    monkeypatch.setenv("GROQ_API_KEY", "")
    argv = []
    monkeypatch.setattr("os.execvp", lambda cmd, args: argv.extend(args))
    original = httpx.Client.send
    exec(browser_v71.DOCUMENTS, {})
    assert argv == ["streamlit", "run", "app.py"] and original is httpx.Client.send


def test_browser_form_unscored_then_blocked_error(docs, transport, monkeypatch, caplog):
    from streamlit.testing.v1 import AppTest
    from deploy.intelligence import questions

    calls, queue = transport
    queue.extend(sequence(2))
    monkeypatch.setattr(questions, "test_pipe", docs, raising=False)
    app = AppTest.from_string("""
import streamlit as st
from deploy.intelligence import questions
st.session_state.setdefault("results", {})
questions.render_qa(questions.test_pipe, "profile-0.pdf")
""", default_timeout=30).run()
    app.checkbox[0].check().run()
    app.multiselect[0].unselect("profile-2.pdf").run()
    assert not app.checkbox[1].value
    app.text_input[0].input(QUESTION)
    app.checkbox[2].check()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(calls) == 3 and not queue
    assert any("Skills" in line.value for line in app.text)
    assert all(any(f"profile-{doc}.pdf · Page 4" in line.value for line in app.text) for doc in [0, 1])

    def search(*args, **kwargs):
        raise RuntimeError("sensitive-diagnostic-must-not-appear")

    monkeypatch.setattr(evidence, "search", search)
    app.button[0].click().run()
    assert not app.exception and "retrieval" in app.error[0].value
    assert not app.session_state["results"] and len(calls) == 3
    assert "stage=retrieval" in caplog.text
    assert "sensitive-diagnostic" not in app.error[0].value + caplog.text


def test_port_inspection_resolves_host_binding(monkeypatch, capsys):
    monkeypatch.setattr(browser_v71, "local_only", lambda: None)
    replies = iter(["test", '{"8501/tcp":[{"HostPort":"13539"}]}',
                    '["streamlit","Browser check blocked an unexpected request","private"]'])
    monkeypatch.setattr(browser_v71, "docker", lambda *args: next(replies))
    browser_v71.identify(13539)
    message = capsys.readouterr().out
    assert "Known synthetic guard: True" in message and "private" not in message


@pytest.mark.parametrize("question", ["Explain the document?", "Explain the document.", "Explain the document in structured way?", "Explain the document in a structured way.", "Summarize this document."])
def test_overview_in_browser_preserves_sections_and_rejects_bad_reference(docs, transport, monkeypatch, question):
    from streamlit.testing.v1 import AppTest
    from deploy.intelligence import questions

    calls, queue = transport
    content = dict(sections=[dict(line="Skills: Python", excerpt_ids=[1]),
                             dict(line="Projects: River dashboard", excerpt_ids=[3])],
                   explanation="The profile describes skills and projects.", values=[])
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=ids)
                 for i, ids in enumerate([dict(ref_1=1), dict(ref_1=3), dict(ref_1=1, ref_2=3)], 1)}
    queue.extend([dict(answers=[content]), dict(grounded=True, addresses_question=True,
                                                covers_documents=True, release_scope="full", decisions=decisions)])
    monkeypatch.setattr(questions, "test_pipe", docs, raising=False)
    app = AppTest.from_string("""
import streamlit as st
from deploy.intelligence import questions
st.session_state.setdefault("results", {})
questions.render_qa(questions.test_pipe, "profile-0.pdf")
""", default_timeout=30).run()
    app.text_input[0].input(question)
    app.checkbox[1].check()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert [stage for stage, _ in calls] == ["OverviewDraft", "SummaryReview"]
    assert len(calls[0][1]["excerpts"]) == 5
    assert any("River dashboard" in line.value for line in app.text)
    assert all(any(f"profile-0.pdf · Page {i}" in line.value for line in app.text) for i in [1, 3])
    queue.append(dict(answers=[dict(content, sections=[dict(line="Unknown", excerpt_ids=[99])])]))
    app.button[0].click().run()
    assert len(calls) == 3 and app.error and not app.exception
    assert not app.session_state["results"]
    assert any("unknown excerpt ID" in line.value for line in app.text)


def test_partial_summary_shows_only_approved_section_and_source(docs, transport, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from deploy.intelligence import questions

    calls, queue = transport
    content = dict(sections=[dict(line="Invented employer", excerpt_ids=[2]),
                             dict(line="Projects: River dashboard", excerpt_ids=[3])],
                   explanation="Invented explanation.", values=[])
    decisions = {"claim_1": dict(decision="unsupported", evidence_ids=dict(ref_1=0)),
                 "claim_2": dict(decision="supported", evidence_ids=dict(ref_1=3)),
                 "claim_3": dict(decision="unsupported", evidence_ids=dict(ref_1=0, ref_2=0))}
    queue.extend([dict(answers=[content]), dict(grounded=True, addresses_question=True,
                  covers_documents=True, release_scope="partial", decisions=decisions)])
    monkeypatch.setattr(questions, "test_pipe", docs, raising=False)
    app = AppTest.from_string("""
import streamlit as st
from deploy.intelligence import questions
st.session_state.setdefault("results", {})
questions.render_qa(questions.test_pipe, "profile-0.pdf")
""", default_timeout=30).run()
    app.text_input[0].input("Explain the document?")
    app.checkbox[1].check()
    app.button[0].click().run()
    assert len(calls) == 2 and not app.exception and not app.error
    assert any("Partial summary" in w.value for w in app.warning)
    shown = "\n".join(v.value for v in app.text)
    assert "River dashboard [E1]" in shown and "E1 · profile-0.pdf · Page 3" in shown
    assert "Invented" not in shown and "Page 2" not in shown and "unsupported=2" in shown


def test_ordinary_question_uses_both_passages_without_switching_to_overview(docs, transport, monkeypatch):
    monkeypatch.setattr(docs.pool.reranker, "predict", lambda pairs: [.9] * len(pairs))
    calls, queue = transport
    question = "Which skill and project are listed?"
    rows = evidence.passages(docs, ["profile-0.pdf"], question)
    citations = [dict(passage=next(i for i, r in enumerate(rows, 1) if text in r["text"]), quote=text)
                 for text in ("Python", "River dashboard")]
    queue.extend([dict(answers=[dict(answer="Python and River dashboard.", explanation="Skill and project.",
                                    values=[], citations=citations)]),
                  focused_review([1, 2], [1, 2])])
    result = evidence.answer(docs, ["profile-0.pdf"], question, [])
    assert [stage for stage, _ in calls] == ["Draft", "AnswerReview"]
    assert calls[-1][1]["passages"] == calls[0][1]["passages"]
    assert [q["passage"] for q in calls[-1][1]["evidence"]] == [c["passage"] for c in citations]
    assert result.section_sources == [[1, 2]]
    assert [src.page for src in result.sources] == [1, 3]


def test_pdf_layouts_from_upload_through_summary_and_focused_query(transport, monkeypatch):
    """Real PDF parsing, OCR and citation binding with deterministic model fixtures."""
    from scripts.check_pdf_reliability import cases
    from scripts.check_user_documents import fixtures

    monkeypatch.delenv("SESSION_AI", raising=False)
    calls, queue = transport
    pool, index = Resources(), Index()
    pool.models = lambda: index
    pool.discard = lambda uid: index.hits.pop(uid)
    pool.reranker = SimpleNamespace(predict=lambda pairs: [.9] * len(pairs))
    samples = list(cases()) + [
        ("resume", fixtures()[0]["resume.pdf"], "Where did they study?", "Larch College", 2),
        ("invoice", pdf_bytes([("Tax invoice", "Balance due USD 45.25")]), "What is due?", "USD 45.25", 1),
    ]
    for kind, data, question, target, page in samples:
        session, name = Workspace(pool), kind + ".pdf"
        try:
            stats = session.upload(name, "application/pdf", data)
            assert stats["chunks"] and (kind != "scan" or stats["ocr"])
            query = "Explain the document in structured way?"
            broad = evidence.passages(session, [name], query)
            spans = evidence.overview_excerpts(broad)
            ref = next(i for i, s in enumerate(spans, 1)
                       if target in s.quote and broad[s.passage - 1]["page"] == page)
            section = dict(line=target, excerpt_ids=[ref])
            content = dict(sections=[section], explanation=target, values=[])
            flags = dict(grounded=True, addresses_question=True, covers_documents=True)
            queue.extend([dict(answers=[content]), dict(flags, release_scope="full", decisions={
                f"claim_{i}": dict(decision="supported", evidence_ids=dict(ref_1=ref)) for i in (1, 2)})])
            summary = evidence.answer(session, [name], query, [])
            assert summary.section_sources == [[1]]
            rows = evidence.passages(session, [name], question)
            passage = next(i for i, row in enumerate(rows, 1)
                           if target in row["text"] and row["page"] == page)
            queue.extend([dict(answers=[dict(answer=target, explanation=target, values=[target],
                                             citations=[dict(passage=passage, quote=target)])]), focused_review([1], [1], [1])])
            focused = evidence.answer(session, [name], question, [])
            review = "VisualReview" if any(r["visual"] for r in rows) else "AnswerReview"
            assert [stage for stage, _ in calls[-4:]] == ["OverviewDraft", "SummaryReview", "Draft", review]
            for result in (summary, focused):
                source, = result.sources
                chunk = session.all_chunks[name][source.chunk_index]
                assert source.document_id == chunk.source_file == session.collection_ids[name]
                assert source.page == page == chunk.page_number + 1
                assert target in source.quote and source.quote in evidence.normalize(chunk.text)
                assert result.status == "supported" and result.answer == target
        finally:
            session.clear()
            assert not pool.sessions and not pool.pending and not index.hits


@pytest.mark.parametrize("flags,expected", [
    ([], "documents"), (["--documents"], "documents"),
    (["--summary-check"], "summary-check"), (["--synthetic"], "synthetic"),
])
def test_launcher_mode_is_explicit_and_exclusive(flags, expected, monkeypatch):
    monkeypatch.setattr(browser_v71, "launch_command", lambda: ["streamlit", "run", "app.py"])
    monkeypatch.setattr(sys, "argv", ["browser_v71.py", *flags])
    monkeypatch.setenv("GROQ_API_KEY", "offline-only")
    monkeypatch.setattr("builtins.input", lambda _: {"documents": "DOCUMENTS", "summary-check": "SUMMARY",
                                                    "synthetic": "COMPARE"}[expected])
    if expected == "synthetic":
        monkeypatch.setattr(browser_v71, "SAMPLES", {})
    chosen = []

    def record_launch(cmd, key, cid, mode, *, inspect_value=False):
        chosen.append((mode, inspect_value))

    monkeypatch.setattr(browser_v71, "run", record_launch)
    browser_v71.main()
    assert chosen == [(expected, False)]
    monkeypatch.setattr(sys, "argv", ["browser_v71.py", "--documents", "--summary-check"])
    with pytest.raises(SystemExit):
        browser_v71.main()
    assert chosen == [(expected, False)]

    monkeypatch.setattr(sys, "argv", ["browser_v71.py", *flags, "--inspect-value"])
    if expected == "documents":
        # Each launch consumes the credential from its process environment.
        monkeypatch.setenv("GROQ_API_KEY", "offline-only")
        browser_v71.main()
        assert chosen == [(expected, False), (expected, True)]
    else:
        with pytest.raises(SystemExit, match="Private inspection requires document mode"):
            browser_v71.main()
        assert chosen == [(expected, False)]


def test_summary_guard_is_a_fixed_form_and_cannot_send_other_questions(docs, transport, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from deploy.intelligence import questions

    calls, queue = transport
    monkeypatch.setattr(cli, "main", lambda: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO("offline-only\n"))
    monkeypatch.setattr(sys, "argv", ["-c", "streamlit", "run", "app.py"])
    monkeypatch.setenv("DOCAI_SUMMARY_QUESTION", "")
    monkeypatch.setenv("DOCAI_SUMMARY_STARTED", "0")
    guarded = {}
    exec(browser_v71.SUMMARY_CHECK, guarded)
    with pytest.raises(model_pair.InferenceError, match="Summary check blocked"):
        evidence.answer(docs, ["profile-0.pdf"], "Explain the document?", [])
    assert calls == [] and guarded["stages"] == ["OverviewDraft", "SummaryReview"]

    monkeypatch.setattr(questions, "test_pipe", docs, raising=False)
    app = AppTest.from_string("""
import streamlit as st
from deploy.intelligence import questions
st.session_state.setdefault("results", {})
questions.render_qa(questions.test_pipe, "profile-0.pdf")
""", default_timeout=30).run()
    assert not app.text_input and not app.multiselect and len(app.checkbox) == 1
    assert any(line.value == guarded["question"] for line in app.text)
    assert app.button[0].label == "Run fixed summary"
    app.button[0].click().run()
    assert app.warning and not calls
    queue.extend([
        dict(answers=[dict(sections=[dict(line="Skills: Python", excerpt_ids=[1])],
                           explanation="The profile lists Python.", values=[])]),
        dict(grounded=True, addresses_question=True, covers_documents=True, release_scope="full",
             decisions={f"claim_{i}": dict(decision="supported", evidence_ids=dict(ref_1=1)) for i in (1, 2)}),
    ])
    app.checkbox[0].check()
    app.button[0].click().run()
    assert not app.exception and not app.error and not app.button
    assert any("Skills: Python" in line.value for line in app.text)
    assert [schema for schema, _ in calls] == ["OverviewDraft", "SummaryReview"]
    assert all(body["question"] == guarded["question"] for _, body in calls)
    assert not guarded["stages"]
    with pytest.raises(model_pair.InferenceError, match="Summary check blocked"):
        evidence.answer(docs, ["profile-0.pdf"], guarded["question"], [])
    assert len(calls) == 2


def test_identify_previous_summary_launcher(monkeypatch, capsys):
    monkeypatch.setattr(browser_v71, "local_only", lambda: None)
    replies = iter(["id", '{"8501/tcp":[{"HostPort":"4896"}]}',
                    '["streamlit", "Summary check blocked an unexpected request. No retry.", "private"]'])
    monkeypatch.setattr(browser_v71, "docker", lambda *args: next(replies))
    browser_v71.identify(4896)
    message = capsys.readouterr().out
    assert "Known summary guard: True" in message and "private" not in message
