"""
WahalaWatch backend
--------------------
A single FastAPI app that:

  1. Serves the frontend (static/index.html) at "/".
  2. Proxies real speech-to-text to OpenAI Whisper at POST /transcribe.
  3. Stores citizen reports (with an optional photo) in SQLite and exposes
     them to the Government and Contractor views at /api/reports.
  4. Lets Government "finally ascertain" a report's severity with an
     AI vision call (falls back to a deterministic heuristic if no
     OPENAI_API_KEY is configured, so the demo never goes blank).
  5. Lets Contractors upload photos of completed work.
  6. Lets Government view those contractor photos and generate (or
     hand-write) an inspection/completion report from them.

Everything is deliberately dependency-light (stdlib sqlite3, no ORM) so it
deploys as a single Render web service with no external database.

Setup (local):
    1. python3 -m venv venv && source venv/bin/activate
    2. pip install -r requirements.txt
    3. export OPENAI_API_KEY=sk-...        (optional — see README)
    4. uvicorn app:app --reload --port 8000
    5. open http://localhost:8000
"""

import base64
import json
import os
import secrets
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# DATA_DIR should point at a persistent disk in production (see render.yaml).
# Without one, Render's filesystem is ephemeral and both the DB and uploaded
# photos are wiped on every redeploy/restart — fine for a quick demo, but
# worth knowing about.
DATA_DIR = Path(os.environ.get("DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "wahalawatch.db"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="WahalaWatch")

# Same-origin in production (frontend is served by this app), but left open
# so the API can also be hit directly (e.g. from a separately hosted frontend
# during development).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

# ---------------------------------------------------------------------------
# OpenAI client (optional). If no key is configured, every AI feature below
# falls back to a deterministic heuristic so the app still works end to end.
# ---------------------------------------------------------------------------
_openai_client = None


def get_openai_client():
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from openai import OpenAI

    _openai_client = OpenAI()
    return _openai_client


LANG_HINTS = {
    "English": "en",
    "Yorùbá": "yo",
    "Hausa": "ha",
    "Pidgin": "en",
    "Igbo": None,
}

VALID_SEVERITIES = {"low", "medium", "high"}
STATUS_STEPS = ["Pending", "Assigned", "In Progress", "Completed"]
CONTRACTORS_BY_CATEGORY = {
    "Road Infrastructure": "HighwayCare Ltd",
    "Water Supply": "WaterWorks Ltd",
    "Power Supply": "PowerGrid Ltd",
}


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY,
                lang TEXT,
                lga TEXT,
                transcript TEXT,
                category TEXT,
                severity TEXT,
                recommendation TEXT,
                duplicate_confidence REAL,
                contractor TEXT DEFAULT 'Unassigned',
                status TEXT DEFAULT 'Pending',
                resident_image_path TEXT,
                gov_severity TEXT,
                gov_severity_reasoning TEXT,
                gov_severity_ascertained_at TEXT,
                completion_report TEXT,
                completion_report_at TEXT,
                created_at TEXT
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS contractor_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id TEXT NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
                image_path TEXT NOT NULL,
                note TEXT,
                uploaded_at TEXT
            )
            """
        )
        seed_if_empty(db)


def seed_if_empty(db):
    row = db.execute("SELECT COUNT(*) AS c FROM reports").fetchone()
    if row["c"] > 0:
        return
    demo = [
        dict(
            id="WW-1042", lang="Yorùbá", lga="Ikorodu, Lagos",
            transcript="This road is badly damaged, vehicles cannot pass anymore.",
            category="Road Infrastructure", severity="high",
            recommendation="Assign contractor immediately",
            contractor="RoadFix Ltd", status="In Progress", duplicate_confidence=0.14,
        ),
        dict(
            id="WW-1043", lang="Hausa", lga="Kano Municipal",
            transcript="The tap water has stopped flowing in our area.",
            category="Water Supply", severity="medium",
            recommendation="Notify Water Board",
            contractor="WaterWorks Ltd", status="Assigned", duplicate_confidence=0.05,
        ),
        dict(
            id="WW-1044", lang="Pidgin", lga="Port Harcourt, Rivers",
            transcript="Electricity has been out since yesterday, we cannot charge phones.",
            category="Power Supply", severity="high",
            recommendation="Contact Electricity Distribution Company",
            contractor="PowerGrid Ltd", status="Completed", duplicate_confidence=0.31,
        ),
        dict(
            id="WW-1045", lang="Igbo", lga="Owerri, Imo",
            transcript="This road is full of big potholes, vehicles cannot move well.",
            category="Road Infrastructure", severity="high",
            recommendation="Assign contractor for urgent repair",
            contractor="HighwayCare Ltd", status="Assigned", duplicate_confidence=0.42,
        ),
    ]
    for r in demo:
        db.execute(
            """
            INSERT INTO reports (id, lang, lga, transcript, category, severity,
                recommendation, duplicate_confidence, contractor, status, created_at)
            VALUES (:id, :lang, :lga, :transcript, :category, :severity,
                :recommendation, :duplicate_confidence, :contractor, :status, :created_at)
            """,
            {**r, "created_at": now_iso()},
        )


init_db()


def new_report_id():
    return "WW-" + secrets.token_hex(3).upper()


def row_to_summary(r: sqlite3.Row, db: sqlite3.Connection) -> dict:
    images = db.execute(
        "SELECT id, image_path, note, uploaded_at FROM contractor_images WHERE report_id = ? ORDER BY id",
        (r["id"],),
    ).fetchall()
    return {
        "id": r["id"],
        "lang": r["lang"],
        "lga": r["lga"],
        "transcript": r["transcript"],
        "category": r["category"],
        "severity": r["severity"],
        "recommendation": r["recommendation"],
        "duplicate_confidence": r["duplicate_confidence"],
        "contractor": r["contractor"],
        "status": r["status"],
        "resident_image": ("/uploads/" + Path(r["resident_image_path"]).name) if r["resident_image_path"] else None,
        "gov_severity": r["gov_severity"],
        "gov_severity_reasoning": r["gov_severity_reasoning"],
        "completion_report": r["completion_report"],
        "created_at": r["created_at"],
        "contractor_images": [
            {
                "id": img["id"],
                "url": "/uploads/" + Path(img["image_path"]).name,
                "note": img["note"],
                "uploaded_at": img["uploaded_at"],
            }
            for img in images
        ],
    }


def get_report_or_404(db, report_id: str) -> sqlite3.Row:
    row = db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"No report with id {report_id}")
    return row


def save_upload(upload: UploadFile, prefix: str) -> Path:
    suffix = Path(upload.filename or "").suffix or ".jpg"
    if suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
        suffix = ".jpg"
    filename = f"{prefix}_{secrets.token_hex(4)}{suffix}"
    dest = UPLOAD_DIR / filename
    with dest.open("wb") as out:
        out.write(upload.file.read())
    return dest


def image_to_data_uri(path: Path) -> str:
    ext = path.suffix.lstrip(".").lower() or "jpeg"
    if ext == "jpg":
        ext = "jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/{ext};base64,{b64}"


# ---------------------------------------------------------------------------
# Heuristic fallbacks (used whenever OPENAI_API_KEY is not configured, or the
# AI call fails for any reason — the demo should never hard-fail).
# ---------------------------------------------------------------------------
HIGH_WORDS = ["cannot", "can not", "badly", "urgent", "emergency", "immediately",
              "since yesterday", "no fit", "collapsed", "collapse", "flooded", "damaged"]
MED_WORDS = ["stopped", "stop", "issue", "problem", "matter", "slow"]


def heuristic_severity(transcript: str, has_image: bool) -> dict:
    t = (transcript or "").lower()
    severity = "low"
    if any(w in t for w in HIGH_WORDS):
        severity = "high"
    elif any(w in t for w in MED_WORDS):
        severity = "medium"
    reasoning = (
        "Heuristic fallback (no OPENAI_API_KEY configured on the server): "
        "severity inferred from keywords in the transcript"
        + (" and confirmed against the attached photo would normally happen here." if has_image
           else "; no photo was attached, so this is text-only.")
    )
    return {"severity": severity, "reasoning": reasoning}


def heuristic_completion_report(report_row: sqlite3.Row, images: list) -> str:
    n = len(images)
    notes = "; ".join([i["note"] for i in images if i["note"]]) or "no notes provided"
    return (
        f"Inspection summary for {report_row['id']} ({report_row['category']} — {report_row['lga']}).\n\n"
        f"Contractor {report_row['contractor']} uploaded {n} photo(s) as evidence of completed work. "
        f"Contractor notes: {notes}.\n\n"
        "This is an automatically generated placeholder report (no OPENAI_API_KEY configured on the "
        "server, so photos could not be visually reviewed). A government officer should open the photos "
        "above and manually confirm the repair quality before closing this case."
    )


# ---------------------------------------------------------------------------
# AI-backed severity ascertainment + completion report generation
# ---------------------------------------------------------------------------
def ai_ascertain_severity(report_row: sqlite3.Row) -> dict:
    client = get_openai_client()
    has_image = bool(report_row["resident_image_path"])
    if client is None:
        return heuristic_severity(report_row["transcript"], has_image)

    prompt = (
        "You are helping a Nigerian local government office triage an infrastructure complaint. "
        f"Category: {report_row['category']}. Resident-reported severity: {report_row['severity']}. "
        f"Transcript (translated to English): \"{report_row['transcript']}\".\n\n"
        "Decide the FINAL severity as one of exactly: low, medium, high. "
        "Respond ONLY as compact JSON: {\"severity\": \"low|medium|high\", \"reasoning\": \"<one or two sentences>\"}."
    )
    content = [{"type": "text", "text": prompt}]
    if has_image:
        img_path = UPLOAD_DIR / report_row["resident_image_path"]
        if img_path.exists():
            content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(img_path)}})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": content}],
            max_tokens=300,
        )
        text = resp.choices[0].message.content.strip()
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
        data = json.loads(text)
        severity = str(data.get("severity", "")).lower().strip()
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"model returned unexpected severity: {severity!r}")
        reasoning = str(data.get("reasoning", "")).strip()
        return {"severity": severity, "reasoning": reasoning or "(no reasoning returned by model)"}
    except Exception as e:
        fallback = heuristic_severity(report_row["transcript"], has_image)
        fallback["reasoning"] = f"AI call failed ({e}); used heuristic fallback instead. " + fallback["reasoning"]
        return fallback


def ai_generate_completion_report(report_row: sqlite3.Row, images: list) -> str:
    client = get_openai_client()
    if client is None or not images:
        return heuristic_completion_report(report_row, images)

    prompt = (
        "You are a Nigerian local government inspection officer. A contractor was assigned to fix an "
        f"infrastructure issue and has uploaded photos as evidence of completed work.\n\n"
        f"Original issue ({report_row['category']}, {report_row['lga']}): \"{report_row['transcript']}\"\n"
        f"Contractor: {report_row['contractor']}\n"
        f"Contractor notes on the photos: "
        + ("; ".join([i["note"] for i in images if i["note"]]) or "none provided")
        + "\n\nWrite a short, professional inspection report (3-5 sentences) assessing whether the photos "
        "show the issue appears resolved, noting apparent work quality, and giving a clear recommendation "
        "(approve completion / request rework / needs in-person follow-up). Do not use markdown headers."
    )
    content = [{"type": "text", "text": prompt}]
    for img in images[:6]:  # cap to keep the request small
        img_path = UPLOAD_DIR / Path(img["image_path"]).name
        if img_path.exists():
            content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(img_path)}})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": content}],
            max_tokens=500,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        report = heuristic_completion_report(report_row, images)
        return f"[AI generation failed ({e}); showing fallback report below]\n\n" + report


# ---------------------------------------------------------------------------
# Routes: health + transcription (unchanged proxy behaviour from server.py)
# ---------------------------------------------------------------------------
@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "ai_enabled": get_openai_client() is not None}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), lang: str = Form("English")):
    client = get_openai_client()
    if client is None:
        raise HTTPException(500, "OPENAI_API_KEY is not set on the server.")

    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    audio_bytes = await file.read()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            kwargs = {"model": "whisper-1", "file": f}
            hint = LANG_HINTS.get(lang)
            if hint:
                kwargs["language"] = hint
            result = client.audio.transcriptions.create(**kwargs)
    except Exception as e:
        raise HTTPException(502, f"Transcription failed: {e}")
    finally:
        os.remove(tmp_path)

    return {"text": result.text, "language_hint_used": LANG_HINTS.get(lang)}


# ---------------------------------------------------------------------------
# Routes: reports
# ---------------------------------------------------------------------------
@app.get("/api/reports")
def list_reports():
    with get_db() as db:
        rows = db.execute("SELECT * FROM reports ORDER BY created_at DESC").fetchall()
        return [row_to_summary(r, db) for r in rows]


@app.get("/api/reports/{report_id}")
def get_report(report_id: str):
    with get_db() as db:
        row = get_report_or_404(db, report_id)
        return row_to_summary(row, db)


@app.post("/api/reports")
async def create_report(
    lang: str = Form("English"),
    lga: str = Form("Unspecified LGA"),
    transcript: str = Form(...),
    category: str = Form("Unclassified"),
    severity: str = Form("low"),
    recommendation: str = Form(""),
    image: Optional[UploadFile] = File(None),
):
    severity = severity.lower()
    if severity not in VALID_SEVERITIES:
        severity = "low"
    report_id = new_report_id()

    image_path_name = None
    if image is not None and image.filename:
        dest = save_upload(image, f"resident_{report_id}")
        image_path_name = dest.name

    with get_db() as db:
        db.execute(
            """
            INSERT INTO reports (id, lang, lga, transcript, category, severity, recommendation,
                duplicate_confidence, contractor, status, resident_image_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Unassigned', 'Pending', ?, ?)
            """,
            (report_id, lang, lga, transcript, category, severity, recommendation,
             round(secrets.randbelow(30) / 100, 2), image_path_name, now_iso()),
        )
        row = get_report_or_404(db, report_id)
        return row_to_summary(row, db)


@app.post("/api/reports/{report_id}/approve")
def approve_report(report_id: str):
    with get_db() as db:
        row = get_report_or_404(db, report_id)
        contractor = row["contractor"]
        if contractor == "Unassigned":
            contractor = CONTRACTORS_BY_CATEGORY.get(row["category"], "General LGA Contractor")
        db.execute(
            "UPDATE reports SET status = 'Assigned', contractor = ? WHERE id = ?",
            (contractor, report_id),
        )
        return row_to_summary(get_report_or_404(db, report_id), db)


@app.post("/api/reports/{report_id}/reject")
def reject_report(report_id: str):
    with get_db() as db:
        get_report_or_404(db, report_id)
        db.execute("UPDATE reports SET status = 'Rejected' WHERE id = ?", (report_id,))
        return row_to_summary(get_report_or_404(db, report_id), db)


@app.post("/api/reports/{report_id}/advance")
def advance_report(report_id: str):
    """Contractor moves a report to the next status step."""
    with get_db() as db:
        row = get_report_or_404(db, report_id)
        try:
            idx = STATUS_STEPS.index(row["status"])
        except ValueError:
            idx = 1  # unknown status (e.g. Rejected) — treat as Assigned
        next_status = STATUS_STEPS[min(idx + 1, len(STATUS_STEPS) - 1)]
        db.execute("UPDATE reports SET status = ? WHERE id = ?", (next_status, report_id))
        return row_to_summary(get_report_or_404(db, report_id), db)


@app.post("/api/reports/{report_id}/ascertain-severity")
def ascertain_severity(report_id: str):
    """The 'Government' button: use AI (with graceful heuristic fallback) to
    make a final call on how severe a report really is, given the transcript
    and — if the resident attached one — the photo."""
    with get_db() as db:
        row = get_report_or_404(db, report_id)
        result = ai_ascertain_severity(row)
        db.execute(
            """
            UPDATE reports
            SET gov_severity = ?, gov_severity_reasoning = ?, gov_severity_ascertained_at = ?
            WHERE id = ?
            """,
            (result["severity"], result["reasoning"], now_iso(), report_id),
        )
        return row_to_summary(get_report_or_404(db, report_id), db)


@app.post("/api/reports/{report_id}/contractor-images")
async def upload_contractor_images(
    report_id: str,
    files: List[UploadFile] = File(...),
    note: str = Form(""),
):
    with get_db() as db:
        get_report_or_404(db, report_id)
        saved = []
        for f in files:
            if not f.filename:
                continue
            dest = save_upload(f, f"contractor_{report_id}")
            db.execute(
                "INSERT INTO contractor_images (report_id, image_path, note, uploaded_at) VALUES (?, ?, ?, ?)",
                (report_id, dest.name, note, now_iso()),
            )
            saved.append(dest.name)
        if not saved:
            raise HTTPException(400, "No files were uploaded.")
        return row_to_summary(get_report_or_404(db, report_id), db)


@app.get("/api/reports/{report_id}/contractor-images")
def list_contractor_images(report_id: str):
    with get_db() as db:
        get_report_or_404(db, report_id)
        rows = db.execute(
            "SELECT id, image_path, note, uploaded_at FROM contractor_images WHERE report_id = ? ORDER BY id",
            (report_id,),
        ).fetchall()
        return [
            {"id": r["id"], "url": "/uploads/" + Path(r["image_path"]).name, "note": r["note"], "uploaded_at": r["uploaded_at"]}
            for r in rows
        ]


@app.post("/api/reports/{report_id}/completion-report")
async def completion_report(
    report_id: str,
    manual_text: Optional[str] = Form(None),
    mark_completed: Optional[str] = Form(None),
):
    """Government either (a) asks the AI to draft an inspection report from the
    contractor's uploaded photos, or (b) saves a manually written/edited one.
    Passing mark_completed=true also closes the case."""
    with get_db() as db:
        row = get_report_or_404(db, report_id)
        images = db.execute(
            "SELECT id, image_path, note, uploaded_at FROM contractor_images WHERE report_id = ? ORDER BY id",
            (report_id,),
        ).fetchall()
        images = [dict(i) for i in images]

        if manual_text is not None:
            report_text = manual_text
        else:
            if not images:
                raise HTTPException(400, "No contractor images have been uploaded yet for this report.")
            report_text = ai_generate_completion_report(row, images)

        db.execute(
            "UPDATE reports SET completion_report = ?, completion_report_at = ? WHERE id = ?",
            (report_text, now_iso(), report_id),
        )
        if mark_completed and mark_completed.lower() in {"true", "1", "yes"}:
            db.execute("UPDATE reports SET status = 'Completed' WHERE id = ?", (report_id,))

        return row_to_summary(get_report_or_404(db, report_id), db)


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


# Serve any other static assets placed alongside index.html (favicons, etc.)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
