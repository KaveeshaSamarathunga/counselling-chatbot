# Ontology-enhanced RAG counselling support chatbot

A local chatbot that gives undergraduates preliminary guidance. It is not a counsellor.

| File | Purpose |
|---|---|
| `ontology.ttl` | Concerns, documents, services and the relationships between them |
| `knowledge.py` | Reads the ontology with SPARQL. Run it to print the ontology |
| `kb/` | Knowledge base. Files starting `inst_` are about your university |
| `ingest.py` | Cleans, chunks, embeds and indexes `kb/` |
| `rag.py` | The full pipeline from question to answer |
| `app.py` | Streamlit chat interface |
| `evaluate.py` | Runs `evaluation/test_cases.csv` with and without the ontology |
| `crisis_contacts.json` | Emergency contacts. Confirm these yourself |
| `config.py` | Every setting |

## Install
1. Install Python 3.10 or newer, and Ollama from https://ollama.com/download
2. In this folder:

```
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac or Linux)
pip install -r requirements.txt
```

## Run
```
python knowledge.py
python ingest.py
streamlit run app.py
python evaluate.py
```

Run `ingest.py` again after any change in `kb/`. It skips files that still contain `[REPLACE`.

## Tune MIN_SIMILARITY
Run `evaluate.py` and compare the `best sim` column. Choose a value in `config.py` that sits between the
queries that should be answered and T11/T12. If the two groups overlap, keep the value low and rely on the
model's own instruction to abstain. Report the overlap as a limitation.

## Problems
- **Connection refused**: open the Ollama app, or run `ollama serve`.
- **Model not found**: check the names with `ollama list`.
- **Very slow or out of memory**: use `llama3.2:1b` in `config.py` and pull it.
- **Collection does not exist**: run `python ingest.py`.
