from contextlib import asynccontextmanager
from datetime import datetime, timezone
import sqlite3

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from backend.database import init_db, insert_event, get_events


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="FuzNex Smart Surveillance API",
    version="0.1.0",
    lifespan=lifespan
)


class EventCreate(BaseModel):
    camera_id: str = Field(min_length=1, max_length=100)
    event_type: str = Field(min_length=1, max_length=100)
    occurred_at: datetime

    @field_validator("occurred_at")
    @classmethod
    def validate_timestamp(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamp must include timezone information")

        return value.astimezone(timezone.utc)


class EventRecord(BaseModel):
    id: int
    camera_id: str
    event_type: str
    occurred_at: str
    created_at: str


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "service": "FuzNex Backend",
        "version": "0.1.0"
    }


@app.post("/api/v1/events", response_model=EventRecord, status_code=201)
def create_event(payload: EventCreate):
    try:
        event = insert_event(
            camera_id=payload.camera_id,
            event_type=payload.event_type,
            occurred_at=payload.occurred_at.isoformat()
        )

        return event

    except sqlite3.Error:
        raise HTTPException(
            status_code=500,
            detail="Database error while saving event"
        )


@app.get("/api/v1/events", response_model=list[EventRecord])
def read_events(limit: int = Query(default=50, ge=1, le=100)):
    try:
        return get_events(limit=limit)

    except sqlite3.Error:
        raise HTTPException(
            status_code=500,
            detail="Database error while retrieving events"
        )
