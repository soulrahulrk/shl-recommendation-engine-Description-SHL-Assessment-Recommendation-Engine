# Local setup and deployment

Use Python 3.11 or later in the repository root. The production entry point is `api:app`. Vercel uses [pyproject.toml](pyproject.toml) to select it instead of the older Streamlit app.

## API and tests

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q test_api.py
python -m uvicorn api:app --reload
```

The FastAPI server serves the React client at `/` and `/finder`, OpenAPI at `/docs`, and readiness at `/health`. Deployments only need the dependencies in `requirements.txt`.

## Client development

```sh
cd browser-demo
npm install
npm run build
```

Commit the rebuilt index.html alongside client changes. Both the interface and the API use the same origin.

## Evaluate the public ranker

Install the two spreadsheet readers and run the benchmark from the repository root. It reads the Train-Set sheet, groups expected URLs by query and averages the fraction of expected assessments in each top ten. No external model is called.

```sh
python -m pip install pandas openpyxl
python evaluate.py --catalog
```

## Optional local models

Install `requirements-ml.txt` in an environment with adequate memory for PyTorch. The first semantic startup downloads the embedding model and builds the index in memory using just the individual test catalog.

- Set `SHL_SEMANTIC=1` in the server process to enable embedding retrieval.
- To rerank through Groq, explicitly set `SHL_RERANK=1` and provide `GROQ_API_KEY` through the server environment. This sends the query and candidate assessment text to Groq. Use only data you are authorized to share. Never commit the key.
- Restart the server and inspect `/health`. If an optional component cannot initialize, the service logs a warning and continues with the available ranker. The public deployment uses catalog mode.
- For the legacy Streamlit experience, run `python -m streamlit run streamlit_app.py` with the ML dependencies. Its configuration and prebuilt index are separate from the deployed API.
- Run `python evaluate.py --help` to inspect the original semantic benchmark workflow.
