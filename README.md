# WahalaWatch

A single FastAPI app (`app.py`) that serves the frontend (`static/index.html`)
**and** the backend API from one process — one Render service, no separate
frontend host, no CORS headaches.

## What changed from the original prototype

The original `index.html` ran entirely on an in-browser mock array
(`REPORTS`), and `server.py` only did speech-to-text. Nothing was persisted,
and the "attach a photo" input in the Resident form wasn't wired to anything.

This version:

1. **Wires the resident's photo upload to the backend.** When a resident
   submits a report with a photo, the file is sent to `app.py`, stored on
   disk under `data/uploads/`, and served back at `/uploads/<file>` so
   Government can actually see it in the drawer (`row_to_summary` in
   `app.py`, `residentImageInput` in `static/index.html`).
2. **Adds a "🔎 Ascertain final severity" button in the Government view.**
   It calls `POST /api/reports/{id}/ascertain-severity`, which sends the
   transcript (and photo, if present) to an AI vision model to make a final
   severity call, storing the result and reasoning. If `OPENAI_API_KEY`
   isn't set, it falls back to a deterministic keyword heuristic instead of
   failing, so the demo never breaks mid-pitch.
3. **Adds a contractor photo-upload flow.** In the Contractor view, each
   assigned case now has a file input + note field that POSTs to
   `/api/reports/{id}/contractor-images`. Photos are stored and shown as
   thumbnails to both the contractor and Government.
4. **Adds a Government "write a report from photos" flow.** In the drawer,
   Government can click "📝 Generate inspection report from photos" to have
   the AI look at the contractor's uploaded photos and draft an inspection
   report (or fall back to a template if no API key is set), edit it in a
   textarea, and "Save edited report & mark completed" to persist their own
   wording and close the case.
5. **Persists everything in SQLite** (`data/wahalawatch.db`) instead of an
   in-memory JS array, so reports survive page reloads and are shared across
   anyone hitting the same deployment.

## Project layout

```
app.py              FastAPI app: API + serves the frontend
requirements.txt
render.yaml          Render Blueprint (one-click deploy)
static/index.html    Frontend (fetches the API below via relative paths)
data/                SQLite DB + uploaded images (created automatically)
```

## Run locally

```bash
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # optional, see below
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000 — that's it, frontend and backend are the same
server.

### Without an OpenAI key

The app is designed to demo cleanly even with `OPENAI_API_KEY` unset:

- `/transcribe` (real Whisper transcription) will return a clear 500 error —
  the resident form still works fully via the browser's built-in
  `SpeechRecognition` API or by typing/pasting the report.
- "Ascertain final severity" falls back to a keyword-based heuristic.
- "Generate inspection report from photos" falls back to a template
  summarizing how many photos and notes were submitted, and tells Government
  to review them manually.

With a key set, all three use real AI (`gpt-4o-mini` with vision, and
`whisper-1` for transcription).

## Deploy to Render

**Option A — Blueprint (recommended):**

1. Push this folder to a GitHub repo.
2. In Render, choose **New > Blueprint**, point it at the repo — it will
   read `render.yaml` and provision the web service + a small persistent
   disk automatically.
3. After it's created, set the `OPENAI_API_KEY` environment variable in the
   Render dashboard (Blueprint deliberately leaves it blank — `sync: false`
   — so you don't commit a secret to git).

**Option B — Manual web service:**

1. New > Web Service, connect the repo.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Add environment variable `OPENAI_API_KEY` (optional).
5. **Important:** Render's local disk is ephemeral — every deploy/restart
   wipes it, which means the SQLite DB and uploaded photos disappear. Add a
   Render **Persistent Disk**, mount it at e.g. `/var/data`, and set an
   environment variable `DATA_DIR=/var/data` so `app.py` stores the database
   and uploads there instead of next to the code. `render.yaml` already does
   this for you if you use Option A.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/api/health` | Liveness + whether AI features are enabled |
| POST | `/transcribe` | Real Whisper transcription (multipart: `file`, `lang`) |
| GET | `/api/reports` | List all reports (with resident image URL + contractor images) |
| GET | `/api/reports/{id}` | One report's full detail |
| POST | `/api/reports` | Create a report (multipart: `lang`, `lga`, `transcript`, `category`, `severity`, `recommendation`, optional `image`) |
| POST | `/api/reports/{id}/approve` | Government approves + auto-assigns a contractor |
| POST | `/api/reports/{id}/reject` | Government rejects |
| POST | `/api/reports/{id}/advance` | Contractor advances status (Assigned → In Progress → Completed) |
| POST | `/api/reports/{id}/ascertain-severity` | **Government button**: AI (or heuristic) determines final severity |
| POST | `/api/reports/{id}/contractor-images` | Contractor uploads work photos (multipart: `files[]`, `note`) |
| GET | `/api/reports/{id}/contractor-images` | List a report's contractor photos |
| POST | `/api/reports/{id}/completion-report` | Generate (AI/heuristic) or save (`manual_text`) an inspection report; `mark_completed=true` also closes the case |

## Notes / next steps for a real deployment

- Swap SQLite for Postgres if you expect concurrent writers at scale — the
  DB layer is isolated in `get_db()`/`init_db()` in `app.py`, so this is a
  contained change.
- Add authentication in front of the Government and Contractor views before
  using this with real data — right now anyone who can reach the app can act
  as any role, which is fine for a hackathon/investor demo but not for
  production.
- The multilingual "original language" quotes shown for the four seeded demo
  reports are illustrative only; real submissions store whatever the
  resident actually typed/spoke, with no separate machine translation layer
  yet.
