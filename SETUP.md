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
python evaluate.py --hybrid
python evaluate.py --deployed
```

## Models

MiniLM and FLAN-T5-small run on CPU with the checked-in ONNX models, without external requests or model credentials. Inspect the [MiniLM files](data/minilm/) and [FLAN files](data/flan/) for provenance and licenses. Rebuild vectors after editing the catalog with `python -m shl_service.semantic`. Set `SHL_SEMANTIC=0` or `SHL_RERANK=0` to disable an inference stage and restart the server. Check /health for readiness and /recommend for per-query status.

The earlier Streamlit experiments, FAISS scripts and Groq configuration use requirements-ml.txt and are separate from the live FastAPI service.
