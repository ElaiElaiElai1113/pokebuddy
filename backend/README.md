# Pokebuddy Backend

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: use the `.venv` above for backend work going forward (avoid system/global Python).

## Configure

```bash
export OPENAI_API_KEY=your_key_here
export POKEBUDDY_DATA_PATH=data/pokedex.json
# Optional: override to a comma-separated list of dataset files
# export POKEBUDDY_DATA_PATHS=data/pokedex.json,data/types.json,data/moves.json,data/items.json
```

## Ingest the dataset

```bash
python manage.py runserver
# in another terminal
curl -X POST http://localhost:8000/api/ingest
```

## Chat

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What type is Pikachu?"}'
```
