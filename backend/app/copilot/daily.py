"""Daily autopilot: the morning run starts by itself and the result goes to your phone.

Every day at DAILY_RUN_AT (India time) the server runs the Job Copilot "morning run"
(inbox_reader -> mentor), then sends a short digest to Telegram: new good jobs with links,
recruiters to reply to, interviews, follow-ups due and the mentor's top tasks.

Interview points:
- Scheduling without extra infrastructure: one asyncio background task inside the API
  process (started in FastAPI's lifespan). Fine for one user and one worker; at scale
  you would use a real scheduler (cron, Celery beat, a cloud scheduler).
- Push, not pull: the agent's result comes to the user, so the system works even on
  days the user does not open the site.
- Telegram Bot API is one HTTPS POST: no SDK needed. The bot token stays in backend/.env.
"""

import asyncio
import json
import logging
import urllib.request
from datetime import datetime, timedelta, timezone

from app.config import get_settings
from app.copilot import store
from app.copilot.graph import copilot_db_path, copilot_graph

log = logging.getLogger("copilot.daily")

IST = timezone(timedelta(hours=5, minutes=30))  # India has no daylight saving, so a fixed offset is exact
MORNING_TASK = "Morning run: read my new job emails, add interviews and recruiter invites, then plan my day."
TOP_SCORE = 70           # jobs at or above this are listed with their link
MAX_LISTED = 8
TELEGRAM_LIMIT = 4000    # Telegram allows 4096 characters per message


def seconds_until(run_at: str, now: datetime | None = None) -> float:
    """Seconds from now until the next HH:MM in India time."""
    now = now or datetime.now(IST)
    hour, minute = (int(x) for x in run_at.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


def build_digest(state: dict, jobs: list[dict], stats: dict, site_url: str = "") -> str:
    """Plain text for the phone: what to apply to, who to reply to, what to prepare."""
    today = datetime.now(IST).strftime("%a %d %b")
    lines = [f"Job Copilot · {today}"]
    inbox = state.get("inbox") or {}
    if inbox and not inbox.get("configured"):
        lines.append("Gmail is not set up, so no emails were read.")

    top = sorted((j for j in jobs if j["status"] == "saved" and (j["match_score"] or 0) >= TOP_SCORE and j["link"]),
                 key=lambda j: -(j["match_score"] or 0))
    if top:
        lines.append(f"\nApply today ({len(top)} jobs {TOP_SCORE}%+):")
        for i, j in enumerate(top[:MAX_LISTED], 1):
            lines.append(f"{i}. {j['match_score']}% {j['role']} - {j['company']}\n{j['link']}")
        if len(top) > MAX_LISTED:
            lines.append(f"...and {len(top) - MAX_LISTED} more in the Copilot.")

    invites = [it for it in inbox.get("items", []) if it["kind"] == "recruiter"]
    if invites:
        lines.append("\nReply to these recruiters today:")
        lines += [f"- {it['company']}: {it['role']}" + (f" ({it['match_score']}%)" if it.get("match_score") is not None else "")
                  for it in invites[:6]]

    interviews = [j for j in jobs if j["status"] == "interview"]
    if interviews:
        lines.append("\nInterviews in your pipeline:")
        lines += [f"- {j['company']}: {j['role']}" for j in interviews[:5]]

    if done := inbox.get("auto_applied"):
        lines.append("\nMarked applied from emails: " + ", ".join(j["company"] for j in done))

    due = stats.get("follow_ups_due") or []
    if due:
        lines.append(f"\nFollow-ups due: {len(due)} (" + ", ".join(d["company"] for d in due[:5]) + ")")

    mentor = state.get("mentor") or {}
    if mentor.get("tasks"):
        lines.append(f"\nMentor: {mentor.get('focus', '')}")
        lines += [f"- {t['task']}" + (f" ({t['minutes']} min)" if t.get("minutes") else "") for t in mentor["tasks"][:3]]

    if site_url:
        lines.append(f"\nOpen the Copilot: {site_url.rstrip('/')}/copilot")
    return "\n".join(lines)[:TELEGRAM_LIMIT]


def send_telegram(token: str, chat_id: str, text: str) -> None:
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as res:
        if res.status != 200:
            raise RuntimeError(f"Telegram answered {res.status}")


def telegram_chat_ids(token: str) -> list[dict]:
    """Chats that messaged the bot recently: send 'hi' to your bot, then read your chat id here."""
    with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getUpdates", timeout=20) as res:
        updates = json.loads(res.read().decode()).get("result", [])
    chats = {}
    for u in updates:
        chat = (u.get("message") or {}).get("chat") or {}
        if chat.get("id"):
            chats[chat["id"]] = {"chat_id": str(chat["id"]), "name": chat.get("first_name") or chat.get("title") or ""}
    return list(chats.values())


async def run_daily_once() -> dict:
    """Run the morning agents now, build the digest and send it if Telegram is set up."""
    s = get_settings()
    config = {"configurable": {"thread_id": f"daily-{datetime.now(IST).isoformat(timespec='seconds')}"}}
    state = await copilot_graph.ainvoke({"task": MORNING_TASK, "jd": "", "source": "naukri"}, config)
    db = copilot_db_path()
    jobs, stats = await asyncio.gather(asyncio.to_thread(store.list_jobs, db), asyncio.to_thread(store.stats, db))
    digest = build_digest(state, jobs, stats, s.public_url)
    sent = False
    if s.telegram_bot_token and s.telegram_chat_id:
        await asyncio.to_thread(send_telegram, s.telegram_bot_token, s.telegram_chat_id, digest)
        sent = True
    return {"digest": digest, "sent": sent}


async def daily_loop() -> None:
    """Background task: sleep until DAILY_RUN_AT, run, repeat. One failed day never stops the loop."""
    run_at = get_settings().daily_run_at
    while True:
        wait = seconds_until(run_at)
        log.info("Daily Copilot run in %.0f minutes", wait / 60)
        await asyncio.sleep(wait)
        try:
            result = await run_daily_once()
            log.info("Daily Copilot run done, sent to Telegram: %s", result["sent"])
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Daily Copilot run failed")
        await asyncio.sleep(60)  # never run twice in the same minute
