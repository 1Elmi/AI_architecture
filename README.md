# Content Moderation API

A FastAPI server that classifies text sentiment with DistilBERT and returns an `approved` or `flagged` decision. API keys are stored in SQLite, every moderation request is logged, quotas are per user.

## Structure

```text
AI_architecture/
├── server/
│   ├── main.py              # FastAPI app, auth, rate limit, routes
│   ├── schemas.py           # request and response models
│   ├── db.py                # SQLAlchemy models, engine, API-key hashing
│   ├── create_key.py        # generates a user API key
│   ├── test_moderation.py   # pytest suite
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .dockerignore
├── client/
│   ├── client.ipynb         # integration client
│   ├── .env.example
│   └── requirements.txt
├── README.md
```

## Endpoints

| Method | Route | Auth | What it does |
|---|---|---|---|
| GET | `/` | no | Lists the endpoints |
| GET | `/health` | no | Reports model readiness |
| POST | `/v1/moderate` | Bearer | Classifies text and returns a decision |
| GET | `/v1/usage` | Bearer | Returns the total logged requests for the key |

All `/v1/...` requests need `Authorization: Bearer <API key>`. Each user may make 5 moderation requests per 60 seconds. Validation failures, health checks, and usage reads do not consume the quota.

## Server

### Docker

```bash
cd server
docker build -t moderation-api .
cd ..
docker volume create moderation-data
docker run -d --name moderation-api -p 8000:8000 \
    -v moderation-data:/app/data \
    moderation-api
docker logs -f moderation-api
```

Wait for `Application startup complete`, then create a key:

```bash
docker exec moderation-api python create_key.py you@example.com
```

The command prints `User <id>: sk-...` once. The database stores only a SHA-256 hash of the key.

Test it:

```bash
KEY=sk-...
curl -s localhost:8000/health
curl -s -X POST localhost:8000/v1/moderate \
    -H "Authorization: Bearer $KEY" \
    -H "Content-Type: application/json" \
    -d '{"text":"Great product, works seamlessly!"}'
```

The image bakes the DistilBERT weights into `/opt/hf-cache`, runs as UID 10001, and loads the model offline. The named volume keeps `ai_api.db` across container restarts.

### Local

```bash
cd server
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
DATABASE_URL=sqlite:///./ai_api.db uvicorn main:app --reload
```

Create a key in another shell:

```bash
cd server
DATABASE_URL=sqlite:///./ai_api.db python create_key.py you@example.com
```

### Tests

```bash
cd server
pytest -q
```

## Client

```bash
cd client
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `AI_SERVER_URL` to the server address and `AI_API_KEY` to the generated key, then run the notebook:

```bash
jupyter notebook client.ipynb
```

The notebook checks the root and health routes, positive and negative moderation, validator rejection, invalid authentication, the rate limit, and usage totals. Running it repeatedly within one minute can hit 429 because earlier successful moderation calls share the same quota.

## Notes

- The container runs one Uvicorn worker because each worker would load another model copy. The database-backed quota and usage log are shared across workers, but the model is not.
- The classifier is an dilstilBERT-SST-2 sentiment model, not a toxicity or policy model. Treat `flagged` as a heuristic uncertain cases to review.
