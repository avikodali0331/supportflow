"""Sign in and out. Passwords are scrypt hashes (supportflow/security.py)."""

from __future__ import annotations

import time
from collections import defaultdict, deque

import psycopg
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from supportflow.security import verify_password

from ..deps import check_csrf, current_user, db, render

router = APIRouter()

DEMO_ACCOUNTS = [
    ("Customer", "Mariana Souza", "mariana.souza@supportflow.test", "sees only her own orders"),
    ("Support agent", "Rafael Lima", "rafael.lima@supportflow.test", "works the escalation queue"),
    ("Manager", "Ana Costa", "ana.costa@supportflow.test", "edits policies and reviews decisions"),
]
MAX_FAILURES, WINDOW_SECONDS = 10, 15 * 60
_failures: dict[str, deque] = defaultdict(deque)


def _throttled(key: str) -> bool:
    q, cutoff = _failures[key], time.monotonic() - WINDOW_SECONDS
    while q and q[0] < cutoff:
        q.popleft()
    return len(q) >= MAX_FAILURES


def _safe_next(target: str | None) -> str | None:
    return target if target and target.startswith("/") and not target.startswith("//") else None


@router.get("/login")
def login_page(request: Request, next: str | None = None):
    user = current_user(request)
    if user:
        return RedirectResponse(user.home, status_code=303)
    return render(request, "login.html", demo=DEMO_ACCOUNTS, next=_safe_next(next), email="")


@router.post("/login", dependencies=[Depends(check_csrf)])
def login(request: Request, email: str = Form(""), password: str = Form(""), next: str | None = Form(None),
          conn: psycopg.Connection = Depends(db)):
    client = request.client.host if request.client else "?"
    if _throttled(client):
        raise HTTPException(429, "Too many failed sign-ins. Wait a few minutes and try again.")
    row = conn.execute("""SELECT user_id, role::text, display_name, customer_id, password_hash FROM app_users
                          WHERE lower(email) = lower(%s) ORDER BY user_id LIMIT 1""", (email.strip(),)).fetchone()
    if row is None or not verify_password(password, row[4]):
        _failures[client].append(time.monotonic())
        return render(request, "login.html", 401, demo=DEMO_ACCOUNTS, next=_safe_next(next), email=email,
                      error="That email and password don't match an account.")
    request.session.clear()                       # new session on sign-in
    request.session.update(user_id=row[0], role=row[1], name=row[2], customer_id=row[3])
    home = {"customer": "/orders", "agent": "/agent/queue", "manager": "/manager/policies"}[row[1]]
    return RedirectResponse(_safe_next(next) or home, status_code=303)


@router.post("/logout", dependencies=[Depends(check_csrf)])
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)
