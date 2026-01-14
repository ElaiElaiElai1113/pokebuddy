# Pokebuddy: Pokedex Study Buddy

A web-based Pokedex study buddy that uses Retrieval-Augmented Generation (RAG) over the Purukitto Pokemon dataset. The Django backend indexes the dataset with ChromaDB and serves grounded, citation-based answers to the React chat interface.

## Stack

- Frontend: React + Vite
- Backend: Django + ChromaDB
- Dataset: Purukitto Pokemon dataset (local file)

## Quickstart

### 1) Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
export POKEBUDDY_DATA_PATH=backend/data/purukitto.json
python manage.py runserver
```

Ingest the dataset:

```bash
curl -X POST http://localhost:8000/api/ingest
```

### 2) Frontend

```bash
npm install
npm run dev
```

Open `http://localhost:5173` and start asking questions.

## Configuration

- `OPENAI_API_KEY`: enables grounded generation with citations.
- `POKEBUDDY_DATA_PATH`: points to the Purukitto dataset file.
- `VITE_API_BASE_URL`: frontend API base (default `http://localhost:8000/api`).

## Dataset

Place the Purukitto dataset in `backend/data/` (see `backend/data/README.md`).
# pokebuddy
