"""Job Copilot multi-agent tests with a scripted fake LLM: no API key needed."""

import asyncio
import json
from datetime import date, timedelta

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

import app.copilot.graph as copilot
from app.copilot import store

JD = "GenAI Engineer at Acme, Pune. Needs Python, LangGraph, RAG, Docker. 2-5 years."


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "copilot.db"
    monkeypatch.setattr(copilot, "copilot_db_path", lambda: path)
    monkeypatch.setattr(copilot, "load_profile", lambda: "AI engineer, 3 years, Python, LangGraph, RAG")
    return path


def use_fake_llm(monkeypatch, replies: list[dict]) -> None:
    fake = FakeListChatModel(responses=[json.dumps(r) for r in replies])
    monkeypatch.setattr(copilot, "get_llm", lambda: fake)


def run(coro):
    return asyncio.run(coro)


def nodes(result) -> list[str]:
    return [t["node"] for t in result["trace"]]


ANALYSIS = {"company": "Acme", "role": "GenAI Engineer", "match_score": 82, "matched_skills": ["Python", "LangGraph"],
            "missing_skills": ["Kubernetes"], "verdict": "apply", "reason": "Strong agent and RAG fit."}
PREP = {"questions": [{"q": "How do you evaluate RAG?", "type": "concept", "answer": "..."}], "focus": ["RAGAs"], "pitch": "..."}
OUTREACH = {"recruiter_message": "Hi, I build LangGraph agents...", "short_note": "Hi", "follow_up": "Following up"}


def test_full_pack_pauses_for_approval_then_saves(db, monkeypatch):
    use_fake_llm(monkeypatch, [
        {"agents": ["jd_analyst", "interview_coach", "outreach_writer", "tracker"], "reason": "full pack"},
        ANALYSIS, PREP, OUTREACH,
    ])
    graph = copilot.build_graph()
    config = {"configurable": {"thread_id": "t1"}}
    run(graph.ainvoke({"task": "full pack", "jd": JD, "source": "indeed"}, config))

    paused = run(graph.aget_state(config))
    assert paused.next == ("approve_outreach",)  # waiting for the human
    assert store.list_jobs(db) == []               # nothing saved before approval

    result = run(graph.ainvoke(Command(resume={"approved": True, "edits": {"recruiter_message": "Edited message"}}), config))
    assert nodes(result) == [
        "supervisor", "jd_analyst", "supervisor", "interview_coach", "supervisor",
        "outreach_writer", "approve_outreach", "supervisor", "tracker", "supervisor", "finish",
    ]
    job = store.list_jobs(db)[0]
    assert (job["company"], job["match_score"], job["status"], job["source"]) == ("Acme", 82, "saved", "indeed")
    assert job["message"] == "Edited message"
    assert job["follow_up"] == (date.today() + timedelta(days=3)).isoformat()
    assert "82% match" in result["answer"]


def test_low_match_skips_coach_and_writer(db, monkeypatch):
    use_fake_llm(monkeypatch, [
        {"agents": ["jd_analyst", "interview_coach", "outreach_writer", "tracker"]},
        {**ANALYSIS, "match_score": 30, "verdict": "skip"},
    ])
    graph = copilot.build_graph()
    result = run(graph.ainvoke({"task": "full pack", "jd": JD}, {"configurable": {"thread_id": "t2"}}))

    assert "interview_coach" not in nodes(result) and "outreach_writer" not in nodes(result)
    assert any("dropped" in t["detail"] for t in result["trace"])
    assert store.list_jobs(db)[0]["status"] == "skipped"


def test_no_jd_goes_to_mentor_even_if_llm_asks_for_jd_agents(db, monkeypatch):
    store.add_job(db, {"company": "EY", "role": "GenAI DS", "status": "interview"})
    use_fake_llm(monkeypatch, [
        {"agents": ["jd_analyst", "mentor"]},  # jd_analyst is impossible without a JD
        {"focus": "Prepare for EY", "tasks": [{"task": "Revise RAG eval", "minutes": 30, "why": "weak"}], "warning": ""},
    ])
    graph = copilot.build_graph()
    result = run(graph.ainvoke({"task": "what should I do today?"}, {"configurable": {"thread_id": "t3"}}))

    assert nodes(result) == ["supervisor", "mentor", "supervisor", "finish"]
    assert result["mentor"]["stats"]["by_status"]["interview"] == 1
    assert result["mentor"]["tasks"][0]["task"] == "Revise RAG eval"


def test_bad_llm_json_falls_back_safely(db, monkeypatch):
    fake = FakeListChatModel(responses=["not json at all", "still not json"])
    monkeypatch.setattr(copilot, "get_llm", lambda: fake)
    graph = copilot.build_graph()
    result = run(graph.ainvoke({"task": "plan my day"}, {"configurable": {"thread_id": "t4"}}))
    assert result["plan"] == []
    assert "mentor" in nodes(result)


def test_store_stats_and_follow_ups(tmp_path):
    db = tmp_path / "c.db"
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    store.add_job(db, {"company": "A", "status": "applied", "follow_up": yesterday})
    store.add_job(db, {"company": "B", "status": "offer", "follow_up": yesterday})  # closed: not due
    job = store.add_job(db, {"company": "C", "status": "interview", "questions": "Explain RAG\nWhat is LoRA?"})
    store.update_job(db, job["id"], {"status": "offer"})

    s = store.stats(db)
    assert s["by_status"]["applied"] == 1 and s["by_status"]["offer"] == 2
    assert [d["company"] for d in s["follow_ups_due"]] == ["A"]
    assert s["interview_questions"] == ["Explain RAG", "What is LoRA?"]
    with pytest.raises(ValueError):
        store.add_job(db, {"status": "hired"})


def test_copilot_api_needs_key(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main
    from app.config import Settings

    monkeypatch.setattr(main, "copilot_db_path", lambda: tmp_path / "c.db")
    client = TestClient(main.app)

    monkeypatch.setattr(main, "get_settings", lambda: Settings(copilot_key=""))
    assert client.get("/copilot/jobs").status_code == 403  # switched off when no key is set

    monkeypatch.setattr(main, "get_settings", lambda: Settings(copilot_key="s3cret"))
    assert client.get("/copilot/jobs", headers={"x-copilot-key": "wrong"}).status_code == 401
    ok = client.post("/copilot/jobs", json={"company": "EY", "phone": "+91 90000 00000"}, headers={"x-copilot-key": "s3cret"})
    assert ok.status_code == 200 and ok.json()["phone"] == "+91 90000 00000"


# ------------------------------------------------------------------ inbox reader
from app.copilot import inbox  # noqa: E402


def test_email_rules_sort_job_mail():
    assert inbox.classify("Meeting Details - Video Interview – NewVision Software", "NewVision HR") == "interview"
    assert inbox.classify("You have a new NVite from SightSpectrum", "Naukri") == "recruiter"
    assert inbox.classify("You applied for 22 jobs on 21 Dec", "Naukri") == "applied"
    assert inbox.classify("12 new jobs for you: AI Engineer", "Indeed") == "alert"
    assert inbox.classify("4 steps to dominate the YouTube algorithm", "Sunny") == "other"
    assert inbox.classify("✉️ Job | Agentic AI Developer in Bengaluru", "Cai Info India") == "recruiter"


def test_gmail_query_has_no_inner_quotes():
    # The query is sent as one quoted IMAP string; an inner " makes Gmail answer BAD.
    assert '"' not in inbox.GMAIL_QUERY


def test_parse_html_email_extracts_text_and_phone():
    raw = (
        b"From: EY Talent <talent@ey.com>\r\nSubject: EY Interview | GenAI - DS | R1\r\n"
        b"Date: Wed, 16 Dec 2026 10:00:00 +0530\r\nMessage-ID: <abc@ey.com>\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n\r\n"
        b"<p>Dear Candidate,<br>Round 1 on <b>18 Dec, 11 AM</b>.</p><p>Call me: +91 98765 43210</p>"
    )
    m = inbox.parse_message(raw)
    assert m["kind"] == "interview" and m["received"] == "2026-12-16"
    assert "Round 1 on 18 Dec, 11 AM" in m["text"] and m["phone"] == "+91 98765 43210"


def _email(mid, kind, subject, sender="Naukri <info@naukri.com>"):
    return {"message_id": mid, "kind": kind, "subject": subject, "sender": sender,
            "received": "2026-12-24", "text": "body", "phone": ""}


def test_morning_run_adds_interviews_once(db, monkeypatch):
    from app.config import Settings

    monkeypatch.setattr(copilot, "get_settings", lambda: Settings(gmail_address="me@gmail.com", gmail_app_password="x"))
    emails = [
        _email("<1>", "interview", "Interview scheduled: AI Engineer", "AppZen HR <hr@appzen.com>"),
        _email("<2>", "alert", "15 new jobs for you"),
        _email("<3>", "recruiter", "You have a new NVite"),
    ]
    monkeypatch.setattr(copilot, "fetch_emails", lambda days=3: emails)
    extraction = {"items": [{"n": 1, "company": "AppZen", "role": "AI/ML Engineer", "when": "26 Dec 11 AM", "action": "Join the call"},
                            {"n": 2, "company": "SightSpectrum", "role": "AI ML Engineer", "action": "Reply to the NVite"}]}
    mentor_reply = {"focus": "Prepare for AppZen", "tasks": [{"task": "Revise RAG", "minutes": 30}], "warning": ""}
    use_fake_llm(monkeypatch, [{"agents": ["inbox_reader", "mentor"]}, extraction, mentor_reply,
                               {"agents": ["inbox_reader"]}])

    graph = copilot.build_graph()
    result = run(graph.ainvoke({"task": "morning run"}, {"configurable": {"thread_id": "m1"}}))
    assert nodes(result) == ["supervisor", "inbox_reader", "supervisor", "mentor", "supervisor", "finish"]
    jobs = {j["company"]: j for j in store.list_jobs(db)}
    assert jobs["AppZen"]["status"] == "interview" and jobs["SightSpectrum"]["status"] == "saved"
    assert jobs["AppZen"]["follow_up"] == date.today().isoformat()
    assert result["inbox"]["counts"] == {"interview": 1, "alert": 1, "recruiter": 1}

    # A second run on the same emails adds nothing.
    again = run(graph.ainvoke({"task": "check emails"}, {"configurable": {"thread_id": "m2"}}))
    assert again["inbox"]["counts"] == {} and len(store.list_jobs(db)) == 2


def test_inbox_reader_skips_cleanly_without_gmail(db, monkeypatch):
    from app.config import Settings

    monkeypatch.setattr(copilot, "get_settings", lambda: Settings(gmail_address="", gmail_app_password=""))
    use_fake_llm(monkeypatch, [{"agents": ["inbox_reader"]}])
    result = run(copilot.build_graph().ainvoke({"task": "check emails"}, {"configurable": {"thread_id": "m3"}}))
    assert result["inbox"]["configured"] is False
    assert "Gmail is not set up" in result["answer"]


# ------------------------------------------------------------------ bulk scoring
def test_bulk_scoring_saves_ranked_jobs(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main
    from app.config import Settings

    db = tmp_path / "c.db"
    monkeypatch.setattr(main, "copilot_db_path", lambda: db)
    monkeypatch.setattr(main, "load_profile", lambda: "AI engineer")
    monkeypatch.setattr(main, "get_settings", lambda: Settings(copilot_key="k"))
    use_fake_llm(monkeypatch, [{**ANALYSIS, "company": "Good Co", "match_score": 88},
                               {**ANALYSIS, "company": "Bad Fit", "match_score": 20, "verdict": "skip"}])
    monkeypatch.setattr(main, "BATCH_CONCURRENCY", 1)  # fake LLM replies in order

    long_jd = JD + " Build agents, RAG pipelines and FastAPI services; deploy with Docker on AWS."
    body = {"jobs": [{"jd": long_jd, "link": "https://to.indeed.com/abc"}, {"jd": long_jd + " Java only.", "link": "javascript:alert(1)"}]}
    res = TestClient(main.app).post("/copilot/batch", json=body, headers={"x-copilot-key": "k"})
    events = [json.loads(line[5:]) for line in res.text.splitlines() if line.startswith("data:")]
    scored = [e["result"] for e in events if e["type"] == "scored"]

    assert events[-1]["type"] == "done" and len(scored) == 2
    jobs = {j["company"]: j for j in store.list_jobs(db)}
    assert jobs["Good Co"]["status"] == "saved" and jobs["Good Co"]["link"] == "https://to.indeed.com/abc"
    assert jobs["Bad Fit"]["status"] == "skipped" and jobs["Bad Fit"]["link"] == ""  # unsafe link dropped


def test_bulk_rejects_placeholder_text(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main
    from app.config import Settings

    monkeypatch.setattr(main, "get_settings", lambda: Settings(copilot_key="k"))
    body = {"jobs": [{"jd": "(paste the AppZen JD here)", "link": "https://to.indeed.com/x"}]}
    res = TestClient(main.app).post("/copilot/batch", json=body, headers={"x-copilot-key": "k"})
    assert res.status_code == 422
