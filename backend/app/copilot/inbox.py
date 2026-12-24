"""Read job emails from Gmail over IMAP, read-only.

Interview points:
- Read-only by design: the mailbox is opened with readonly=True and messages are
  fetched with BODY.PEEK, so nothing is marked read, moved or deleted.
- Rules first, LLM second: cheap regex rules sort emails into kinds; only the few
  that matter (interviews, recruiter invites) are sent to the LLM for extraction.
- Gmail needs an App Password (Google account -> Security -> 2-Step Verification ->
  App passwords), never your real password.
"""

import email
import html
import imaplib
import re
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parseaddr, parsedate_to_datetime

GMAIL_HOST = "imap.gmail.com"
# Gmail search syntax (X-GM-RAW): only job-related mail from the last few days.
# No double quotes inside: the whole query is sent as one quoted IMAP string.
GMAIL_QUERY = (
    "newer_than:{days}d (from:naukri.com OR from:indeed.com OR from:indeedemail.com OR "
    "subject:interview OR subject:shortlisted OR subject:(job invite) OR subject:opportunity)"
)

KIND_RULES = [  # first match wins, so the most important kinds come first
    ("alert", re.compile(r"naukrialerts@|jobalert\.indeed\.com", re.I)),  # job-alert senders: lists of jobs
    ("applied", re.compile(r"^\W*indeed application:", re.I)),           # Indeed's "you applied" confirmation
    ("interview", re.compile(r"\b(interview|meeting details|scheduled|round \d|assessment|test link)\b", re.I)),
    ("recruiter", re.compile(r"^\W*job\s*\|", re.I)),  # Naukri recruiter mail: "✉️ Job | Role in City"
    ("recruiter", re.compile(r"\b(nvite|recruiter|invitation to apply|job invite|shortlisted|interested in your profile|"
                             r"viewed your profile|downloaded your resume|opportunity)\b", re.I)),
    ("applied", re.compile(r"\b(you applied|application (was )?(sent|received|submitted)|applied for|thank you for applying)\b", re.I)),
    ("alert", re.compile(r"\b(jobs? for you|job alert|recommended jobs?|matching jobs?|new jobs?|jobs? matching)\b", re.I)),
]
PHONE = re.compile(r"(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b")
# Automatic mail from the job sites themselves (not a person). Their "recruiter" mails are
# notices like "12 recruiters viewed your profile", and the phone in them is YOUR number.
SYSTEM_SENDER = re.compile(
    r"\b(info|naukrialerts|reminder|noreply|no-reply|donotreply|login|indeedapply|alert)@|jobalert\.indeed\.com", re.I
)
# Links that open a single job posting.
JOB_LINK = re.compile(r"naukri\.com/(jd/)?job-listings-|indeed\.com/(viewjob|rc/clk|pagead/clk|m/basecamp/viewjob)|to\.indeed\.com/|"
                      r"cts\.indeed\.com/", re.I)
SKIP_LINK_TEXT = re.compile(r"^(apply( now)?|view( all)?.*|get app|unsubscribe|.*recommendations?|yes|no|help|terms.*|privacy.*)$", re.I)


def classify(subject: str, sender: str) -> str:
    text = f"{subject} {sender}"
    kind = next((kind for kind, rule in KIND_RULES if rule.search(text)), "other")
    if kind == "recruiter" and SYSTEM_SENDER.search(sender):
        return "notice"  # "recruiters are noticing you": useful to know, not a job to track
    return kind


def job_links(html_text: str, limit: int = 40) -> list[dict]:
    """Job postings linked in an email: [{'text': 'AI Engineer', 'url': 'https://...'}], one per URL."""
    seen, out = set(), []
    for href, inner in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html_text, re.S | re.I):
        url = html.unescape(href).strip()
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", inner))).strip()
        if not url.lower().startswith(("https://", "http://")) or not JOB_LINK.search(url):
            continue
        key = url.split("?")[0] if "naukri.com" in url else url
        if key in seen or not text or SKIP_LINK_TEXT.match(text):
            continue
        seen.add(key)
        out.append({"text": text[:150], "url": url[:1000]})
        if len(out) >= limit:
            break
    return out


def _decode(value: str | None) -> str:
    return str(make_header(decode_header(value))) if value else ""


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", raw)
    return html.unescape(re.sub(r"<[^>]+>", " ", raw))


def body_text(msg: Message, max_chars: int = 3000) -> str:
    """Plain text of an email: the text/plain part if there is one, else stripped HTML."""
    plain, rich = "", ""
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_maintype() != "text" or part.get("Content-Disposition", "").startswith("attachment"):
            continue
        payload = part.get_payload(decode=True) or b""
        text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        if part.get_content_subtype() == "plain" and not plain:
            plain = text
        elif part.get_content_subtype() == "html" and not rich:
            rich = _html_to_text(text)
    text = plain or rich
    return re.sub(r"\s+\n", "\n", re.sub(r"[ \t]+", " ", text)).strip()[:max_chars]


def parse_message(raw: bytes) -> dict:
    msg = email.message_from_bytes(raw)
    subject = _decode(msg.get("Subject"))
    name, address = parseaddr(_decode(msg.get("From")))
    try:
        received = parsedate_to_datetime(msg.get("Date")).date().isoformat()
    except (TypeError, ValueError):
        received = ""
    text = body_text(msg)
    rich = "".join(
        (part.get_payload(decode=True) or b"").decode(part.get_content_charset() or "utf-8", errors="replace")
        for part in (msg.walk() if msg.is_multipart() else [msg])
        if part.get_content_type() == "text/html"
    )
    system = bool(SYSTEM_SENDER.search(address))
    phones = [] if system else PHONE.findall(text)  # a site's own mail only shows YOUR number
    return {
        "message_id": (msg.get("Message-ID") or f"{address}|{subject}|{received}").strip(),
        "sender": f"{name} <{address}>" if name else address,
        "subject": subject,
        "received": received,
        "kind": classify(subject, f"{name} {address}"),
        "text": text,
        "phone": phones[0] if phones else "",
        "links": job_links(rich),
    }


def fetch_job_emails(address: str, app_password: str, days: int = 3, limit: int = 40) -> list[dict]:
    """Newest job-related emails, read-only."""
    conn = imaplib.IMAP4_SSL(GMAIL_HOST)
    try:
        conn.login(address, app_password)
        conn.select("INBOX", readonly=True)
        status, data = conn.uid("SEARCH", "X-GM-RAW", f'"{GMAIL_QUERY.format(days=days)}"')
        if status != "OK":
            return []
        uids = data[0].split()[-limit:]
        messages = []
        for uid in reversed(uids):  # newest first
            status, parts = conn.uid("FETCH", uid, "(BODY.PEEK[])")
            if status == "OK" and parts and isinstance(parts[0], tuple):
                messages.append(parse_message(parts[0][1]))
        return messages
    finally:
        try:
            conn.logout()
        except Exception:
            pass
