# ModelOps AI — Enterprise ML Model Deployment & Monitoring Platform

A production-style MLOps platform for deploying, running, and monitoring
Scikit-learn models — built with **FastAPI** (backend) and **Streamlit**
(frontend), no Docker/Kubernetes required.

## Features

- JWT-based user authentication (register/login)
- Upload `.pkl` / `.joblib` Scikit-learn models with automatic metadata detection
- Multiple models, versioning, and active-model selection
- Single prediction (form-based) and batch prediction (CSV upload)
- Prediction confidence / class probabilities where supported
- Feature importance visualization (tree-based and linear models)
- SHAP explanations for individual predictions
- Model evaluation: accuracy, precision, recall, F1, confusion matrix, ROC/AUC
  (classification) and MAE/MSE/RMSE/R² (regression)
- Side-by-side model comparison on the same labeled dataset
- Prediction history with downloadable PDF reports
- System health page with uptime and error logs
- Swagger API docs at `/docs`

## Folder Structure

```
modelops-ai/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app entrypoint (lifespan, CORS, middleware)
│   │   ├── config.py            # Settings (.env-driven, path-resolution)
│   │   ├── database.py          # SQLAlchemy engine/session + SQLite PRAGMAs
│   │   ├── dependencies.py      # Shared FastAPI dependencies (e.g. get_owned_model)
│   │   ├── models/db_models.py  # ORM models (User, MLModel, PredictionLog, ErrorLog)
│   │   ├── schemas/schemas.py   # Pydantic request/response schemas
│   │   ├── auth/auth.py         # Password hashing + JWT (PyJWT)
│   │   ├── auth/rate_limiter.py # In-memory login rate limiting
│   │   ├── routers/             # API route handlers
│   │   ├── services/            # Business logic (model, prediction, metrics, SHAP)
│   │   └── utils/                # Logging, uptime tracking, PDF report generation
│   ├── storage/                 # Uploaded models, reports, SQLite DB, logs
│   ├── .env                     # Configuration
│   ├── requirements.txt
│   ├── runtime.txt              # Python version pin
│   └── run.py                   # `python run.py` to start the API
└── frontend/
    ├── streamlit_app.py         # Login/registration entrypoint
    ├── pages/                   # Multipage Streamlit app
    ├── utils/                   # API client + session-state + CSS loader
    ├── assets/premium_style.css # Premium enterprise theme
    ├── .streamlit/config.toml   # Theme config
    ├── .streamlit/secrets.toml.example  # Template for MODELOPS_API_URL
    ├── requirements.txt
    └── runtime.txt              # Python version pin (3.11) for Streamlit Cloud
```

## Setup & Running Locally

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

The API will be available at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs`.

### 2. Frontend (Streamlit)

In a separate terminal:

```bash
cd frontend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`. Enter the backend URL
(`http://localhost:8000` by default) in the sidebar, register an account, and
log in.

## Deploying

### Frontend on Streamlit Community Cloud

1. Push this repo to GitHub (public or private).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing at:
   - **Repository:** your repo
   - **Branch:** main (or whichever you use)
   - **Main file path:** `frontend/streamlit_app.py`
3. Streamlit Cloud automatically finds `frontend/requirements.txt` and
   `frontend/runtime.txt` (pinned to Python 3.11) since they live next
   to the main file — no extra configuration needed.
4. Deploy your FastAPI backend somewhere reachable over the internet
   first (see below), then in your Streamlit app's **Settings → Secrets**,
   add:
   ```toml
   MODELOPS_API_URL = "https://your-backend-host.example.com"
   ```
   (See `frontend/.streamlit/secrets.toml.example` for reference.) The
   app reads this via `st.secrets`, falling back to the
   `MODELOPS_API_URL` environment variable, then `http://localhost:8000`
   for local development.
5. That's it — no code changes are required for a fresh deploy.

### Backend

Streamlit Community Cloud only hosts the Streamlit app itself; the
FastAPI backend must be deployed separately (Render, Railway, Fly.io, a
VM, etc.) — it's a standard `uvicorn` app with no Docker requirement.
Point the deployed backend at persistent disk storage for `storage/`
(models, uploads, reports, and the SQLite file) if your host uses
ephemeral filesystems, or swap `DATABASE_URL` for a managed Postgres
instance.

## Preparing Models for Best Compatibility

Train and save models using a pandas DataFrame as input so Scikit-learn stores
`feature_names_in_`, which this platform uses for automatic feature-name
detection and validation:

```python
import joblib
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train_dataframe, y_train)   # X_train_dataframe is a pandas DataFrame
joblib.dump(model, "my_model.joblib")
```

## Notes

- Default demo credentials are not seeded — register your own account.
- SQLite is used for zero-config local development (WAL mode enabled for
  better concurrent read/write throughput); swap `DATABASE_URL` in `.env`
  for Postgres/MySQL in production.
- SHAP explanations use `TreeExplainer` when possible, falling back to a
  slower model-agnostic `KernelExplainer`.
- **Change `SECRET_KEY` in `backend/.env`** before deploying anywhere
  beyond local development — the app logs a warning at startup if you
  forget.
- Passwords are capped at 72 characters to match bcrypt's hashing limit
  (longer passwords would otherwise be silently truncated before hashing).
- Login is rate-limited (10 attempts / 5 minutes per IP by default,
  configurable via `LOGIN_RATE_LIMIT_*` in `.env`). This is in-memory and
  per-process — fine for the single-process deployment this project
  targets, but won't hold across multiple backend workers/instances.
- Batch predictions and evaluation CSVs are capped at `MAX_BATCH_ROWS`
  (default 50,000) and `MAX_CSV_SIZE_MB` (default 50 MB) to keep memory
  usage predictable; adjust in `.env` if you need more headroom.

## Audit Changelog (Production Hardening Pass)

A full audit was performed after the initial build. No features were
removed and the UI was not redesigned — the following are internal
fixes and optimizations:

**Bugs fixed**
- `MAX_UPLOAD_SIZE_MB` was defined but never enforced — model and CSV
  uploads now validate size before processing.
- Deleting a model removed the DB row but left its file on disk —
  deletion now also cleans up the underlying file.
- A failed model upload (bad/corrupted pickle) could leave an orphaned
  file on disk — now cleaned up automatically.
- Uploaded model files were never validated as real estimators; a
  non-model pickle would fail confusingly later, at prediction time,
  instead of at upload time.
- The frontend API client built query strings via manual f-string
  interpolation, which broke on values containing spaces/special
  characters (e.g. a target column name); now uses `params=`.
- An unreachable backend previously crashed the Streamlit page with a
  raw `requests` exception; the API client now degrades gracefully.

**Security improvements**
- Pinned `bcrypt==4.0.1` — newer bcrypt releases break `passlib`'s
  version probing and can silently fail password hashing.
- Removed the insecure `allow_origins=["*"]` + `allow_credentials=True`
  CORS combination (not needed since auth uses bearer tokens, not
  cookies).
- Added basic in-memory login rate limiting.
- Capped password length to bcrypt's 72-byte limit to avoid silent
  truncation.
- Startup now logs a warning if the default `SECRET_KEY` is still in use.

**Performance improvements**
- SQLite now runs in WAL journal mode with `synchronous=NORMAL` for
  better concurrent throughput.
- Added indexes on all foreign key columns (`owner_id`, `model_id`,
  `user_id`), which SQLite does not create automatically.
- The in-process model cache is now a bounded, thread-safe LRU cache
  (previously unbounded — a slow memory leak with many uploaded models).
- The Streamlit frontend reuses a single pooled `requests.Session`
  (with retry/backoff) instead of opening a new connection per API call.
- The premium CSS file is now read from disk once per process instead
  of on every page render.

**Code quality / architecture improvements**
- `feature_names`, `input_data`, and `output_data` moved from
  hand-rolled `Text` + `json.dumps`/`json.loads` to native SQLAlchemy
  `JSON` columns, removing duplicated (de)serialization code across
  four modules.
- Consolidated three near-identical "fetch model owned by current user
  or 404" helpers (previously duplicated in three router files) into a
  single shared FastAPI dependency (`app/dependencies.py`).
- Replaced the deprecated `@app.on_event("startup")` with the modern
  `lifespan` context manager.
- Centralized process-uptime tracking (previously duplicated between
  `main.py` and `health_routes.py`) into one helper.
- Added structured request logging middleware (method/path/status/
  latency) for observability.
- Removed dead imports across both backend and frontend.

**Remaining limitations**
- Rate limiting and the model cache are in-memory/per-process; a
  multi-worker or multi-instance deployment would need a shared store
  (Redis, etc.) for both.
- No automated test suite is included; the audit relied on static
  analysis (compilation, unused-import scanning) rather than a live
  network environment, since this sandbox has no outbound internet
  access to install dependencies. A local smoke test end-to-end is
  recommended before an interview demo.
- Uploading and deserializing arbitrary `.pkl`/`.joblib` files carries
  an inherent code-execution risk (this is a property of Python's
  pickle format, not specific to this app) — treat the model upload
  endpoint as trusted-user-only, not public-facing.
- No pagination on list endpoints beyond a simple `limit` cap.

## Deployment Verification Pass

A follow-up audit specifically simulated a clean deployment (fresh
environment, Streamlit Community Cloud constraints, cross-platform
paths). Fixes made in this pass:

- **Relative path bugs**: `MODEL_STORAGE_DIR`, `UPLOAD_STORAGE_DIR`,
  `REPORT_STORAGE_DIR`, `LOG_FILE`, the SQLite database path, and even
  the `.env` file lookup itself were all relative to the process's
  *current working directory* — meaning the app would break if
  launched from anywhere other than `backend/`. All of these now
  resolve to absolute paths anchored at the `backend/` directory
  itself, regardless of where the process is started from or which OS
  it runs on.
- **Stale dependency**: replaced `python-jose` (no release since 2021,
  pulls in an unneeded `ecdsa`/`rsa`/`pyasn1` chain) with the actively
  maintained `PyJWT`.
- **Python version pinning**: added `runtime.txt` (Python 3.11) to both
  `frontend/` and `backend/` for predictable, supported builds on
  Streamlit Community Cloud and other hosts that read it.
- **Streamlit secrets support**: the frontend now reads
  `MODELOPS_API_URL` from `st.secrets` first (the standard way to
  configure a deployed Streamlit Community Cloud app), falling back to
  the environment variable and then localhost — previously it only
  checked the environment variable, which Streamlit Cloud's secrets
  UI doesn't automatically export.
- **Explicit package markers**: added a missing `frontend/utils/__init__.py`
  so the `utils` package doesn't rely on implicit namespace-package
  behavior.
- **PDF report race condition**: report filenames used only a
  second-resolution timestamp, so two concurrent report requests could
  collide and one could overwrite the other's file mid-download; a
  random suffix was added to guarantee uniqueness.
- **Unbounded report storage**: generated PDF reports were never
  cleaned up; the app now prunes old reports beyond a 200-file
  retention cap after each generation.
- Verified with static analysis (all files compile under Python 3.12,
  no circular imports across all 27 backend / 15 frontend internal
  modules, no unused imports) and targeted logic simulations using the
  actual `scikit-learn`/`joblib` libraries available in this
  environment (confirmed `feature_names_in_`, `predict_proba`,
  `is_classifier` behavior matches what the code assumes) plus
  standalone tests of the LRU cache and rate limiter. This sandbox has
  no outbound internet access, so a live `pip install -r
  requirements.txt` could not be executed here — do one local/CI
  install as a final check before relying on this for an interview
  demo.
