import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import APIRouter, Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from transformers import pipeline

from db import APIRequest, User, get_session, hash_api_key, utcnow
from schemas import (
    HealthResponse,
    ModerationRequest,
    ModerationResponse,
    UsageResponse,
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "distilbert-base-uncased-finetuned-sst-2-english",
)
RATE_LIMIT = 5
WINDOW_SECONDS = 60

logger = logging.getLogger(__name__)
ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["sentiment"] = pipeline("sentiment-analysis", model=MODEL_NAME)
    yield
    ml.clear()


app = FastAPI(title="Content Moderation API", version="1.0.0", lifespan=lifespan)
v1_router = APIRouter(prefix="/v1")
bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_session),
) -> User:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = db.scalar(
        select(User).where(User.api_key_hash == hash_api_key(credentials.credentials))
    )
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def check_rate_limit(user: User, db: Session):
    cutoff = utcnow() - timedelta(seconds=WINDOW_SECONDS)
    recent = db.scalar(
        select(func.count())
        .select_from(APIRequest)
        .where(APIRequest.user_id == user.id, APIRequest.timestamp >= cutoff)
    )
    if recent >= RATE_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: {RATE_LIMIT} requests per {WINDOW_SECONDS} seconds",
        )


def log_request(
    db: Session,
    user: User,
    endpoint: str,
    start: float,
    status_code: int,
):
    db.add(
        APIRequest(
            user_id=user.id,
            endpoint=endpoint,
            response_time_ms=(time.perf_counter() - start) * 1000,
            status_code=status_code,
        )
    )
    db.commit()


@app.get("/")
def read_root():
    return {
        "message": "Content moderation API with DistilBERT",
        "endpoints": ["/health", "/v1/moderate", "/v1/usage"],
    }


@app.get("/health", response_model=HealthResponse)
def health_check():
    model_ready = "sentiment" in ml
    return HealthResponse(
        status="healthy" if model_ready else "degraded",
        model_loaded=model_ready,
    )


@v1_router.post("/moderate", response_model=ModerationResponse)
async def moderate_content(
    payload: ModerationRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    check_rate_limit(user, db)
    start = time.perf_counter()
    status_code = status.HTTP_200_OK
    try:
        classifier = ml.get("sentiment")
        if classifier is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Moderation model is not loaded.",
            )

        result = (await asyncio.to_thread(classifier, payload.text))[0]
        label = result["label"]
        score = round(float(result["score"]), 4)
        decision = "approved" if label == "POSITIVE" else "flagged"

        return ModerationResponse(
            user_id=user.id,
            sentiment=label,
            confidence=score,
            decision=decision,
        )
    except HTTPException as exc:
        status_code = exc.status_code
        raise
    except Exception:
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        logger.exception("Moderation inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Moderation failed.",
        )
    finally:
        try:
            log_request(db, user, "/v1/moderate", start, status_code)
        except Exception:
            db.rollback()
            logger.exception("Failed to log moderation request")


@v1_router.get("/usage", response_model=UsageResponse)
def usage(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
):
    total = db.scalar(
        select(func.count())
        .select_from(APIRequest)
        .where(APIRequest.user_id == user.id)
    )
    return UsageResponse(user_id=user.id, total_requests=total or 0)


app.include_router(v1_router)
