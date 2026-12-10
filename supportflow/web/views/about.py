"""How SupportFlow works: when the language model is used, what is prepared ahead of time, and
what happens in real time. Open to everyone, signed in or not, with live counts from the database."""

from __future__ import annotations

import psycopg
from fastapi import APIRouter, Depends, Request

from supportflow.ai import chat_model, embed_model, fast_model

from .. import queries as q
from ..deps import db, render
from .common import one, rows

router = APIRouter()


@router.get("/policies")
def policies(request: Request, conn: psycopg.Connection = Depends(db)):
    """The store's active policies in full, for anyone: decisions cite them by code."""
    return render(request, "policies.html", policies=rows(conn, q.ACTIVE_POLICIES))


@router.get("/how-it-works")
def how_it_works(request: Request, conn: psycopg.Connection = Depends(db)):
    calls = {r["purpose"]: r for r in rows(conn, q.HOW_MODEL_CALLS)}
    return render(request, "how.html", counts=one(conn, q.HOW_DECISIONS), calls=calls,
                  models={"chat": chat_model(), "fast": fast_model(), "embed": embed_model()},
                  available=request.app.state.llm is not None)
