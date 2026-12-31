# SHL Assessment Recommender

[Open the assessment finder](https://shl-finder-rk.vercel.app/) · [Try the API](https://shl-finder-rk.vercel.app/docs) · [Ranking code](shl_service/) · [Setup](SETUP.md)

Paste a job description or a list of skills, set a time budget per assessment, and narrow the results by test type. The finder returns up to ten ranked assessments with descriptions, durations and remote support. **Browse catalog** searches names across all 377 individual test solutions.

The dataset is a [December 2025 snapshot](data/catalog_enriched.json). Some original SHL links now lead to broader product pages. Check availability with SHL before using the results. This tool recommends assessments and does not evaluate applicants.

## Start locally

In an activated Python 3.11+ environment, run

```sh
python -m pip install -r requirements.txt
python -m uvicorn api:app --reload
```

Open [the finder](http://127.0.0.1:8000/) or the [interactive API docs](http://127.0.0.1:8000/docs). The server loads the bundled JSON catalog. The default mode needs no credentials, model downloads or external inference.

## Query the API

```sh
curl http://127.0.0.1:8000/recommend -H 'Content-Type: application/json' -d '{
  "query":"Data analyst with Python, SQL and Excel",
  "limit":3, "max_duration":30, "remote_only":true
}'
```

- `POST /recommend` accepts a nonblank role or skill query up to 5,000 characters. Optional filters include `limit` from 1 to 10, `max_duration` from 1 to 600 minutes, `test_type`, `remote_only` and `adaptive_only`. Unknown durations are excluded when a time limit applies. A time range uses its upper bound.
- The response contains `recommended_assessments`. Each entry includes a name, URL, description, estimated minutes, test types, remote support and adaptive support. A valid query can return an empty list. Invalid inputs return HTTP 422.
- `GET /assessments?limit=50&offset=0` lists the raw catalog. `GET /health` reports the active search mode, catalog size and optional model status.

## Ranking modes

The deployed **catalog** mode weights exact skill names, phrases and rarer terms in titles, test types and descriptions. It expands common synonyms, filters ineligible results, and favors coverage of multiple skills over repeated variants of one skill.

The optional local **semantic** mode builds a FAISS index using sentence-transformers. The optional Groq reranker can reorder retrieved records. Only URLs from the candidate list are accepted. See [setup](SETUP.md) for prerequisites and privacy considerations.

## Evaluation and source

The catalog ranker scored **28.22% Mean Recall@10** on the ten labeled training queries. Two queries had no expected item in the top ten. This small training set was inspected during development. A held-out evaluation is still needed to estimate performance on new roles. Reproduce the measurement with the instructions in [SETUP.md](SETUP.md).

The original training-set evaluation reported Mean Recall@10 of 20.56% for semantic retrieval and 22.11% with LLM reranking. These are historical results for that pipeline. They do not measure the new catalog mode. See [the original approach](APPROACH_DOCUMENT.md), [evaluation script](evaluate.py), [saved submission](rahul_kadyan.csv) and [API tests](test_api.py).

The repository includes the React client in [browser-demo](browser-demo/) and the optional Streamlit interfaces in [app.py](app.py) and [streamlit_app.py](streamlit_app.py). Opening the HTML file directly gives offline name search. Run FastAPI for ranked results.

MIT License. Catalog content and trademarks belong to SHL.
