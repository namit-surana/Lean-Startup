# Production Document RAG API

FastAPI foundation for the public, multi-user document RAG product.

## Phase 1 capabilities

- Environment-backed, validated settings
- Liveness and readiness endpoints
- Request IDs and JSON access logs
- Consistent structured error responses
- Interactive docs outside production
- Automated foundation tests

Database, authentication, uploads and RAG providers are intentionally deferred to later phases.

## Local setup (PowerShell)

From `Production-App/backend`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

## Run

```powershell
.\scripts\run-dev.ps1
```

Or directly:

```powershell
python -m uvicorn app.main:app --reload
```

Useful URLs:

- `http://127.0.0.1:8000/health/live`
- `http://127.0.0.1:8000/health/ready`
- `http://127.0.0.1:8000/docs`

## Test and lint

```powershell
pytest
ruff check .
```

## Configuration

Copy `.env.example` to `.env`. All variables use the `RAG_` prefix:

- `RAG_APP_NAME`
- `RAG_ENVIRONMENT`
- `RAG_VERSION`
- `RAG_LOG_LEVEL`
- `RAG_API_V1_PREFIX`

The `.env` file is local and must never be committed.

## Deployment workflow

The repository root contains:

- `.github/workflows/backend-ci.yml` — tests and lints backend changes.
- `render.yaml` — defines the Render web service as code.
- `.python-version` — keeps local CI and Render on Python 3.13.

Use this release flow:

1. Develop on a feature branch and run tests locally.
2. Push the branch and open a pull request.
3. Merge only after the `Backend CI` check passes.
4. Render deploys the new `main` commit after CI succeeds.
5. Render accepts the deployment only when `/health/ready` returns HTTP 200.

Render must be connected to the GitHub repository as a Blueprint. Do not add
secrets to `render.yaml`; configure future secrets in Render's environment
settings.

After deployment, run:

```powershell
python .\scripts\smoke-test.py https://YOUR-SERVICE.onrender.com
```
