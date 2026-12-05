"""Sign in and out. Passwords are scrypt hashes (supportflow/security.py)."""

from __future__ import annotations

import time
from collections import defaultdict, deque

import psycopg
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from supportflow.security import verify_password

from ..deps import User, check_csrf, current_user, db, render, safe_path

router = APIRouter()

DEMO_ACCOUNTS = [
    ("Customer", "Mariana Souza", "mariana.souza@supportflow.test", "sees only her own orders"),
    ("Support agent", "Rafael Lima", "rafael.lima@supportflow.test", "works the escalation queue"),
    ("Manager", "Ana Costa", "ana.costa@supportflow.test", "edits policies and reviews decisions"),
]
MAX_FAILURES, WINDOW_SECONDS = 10, 15 * 60
_failures: dict[str, deque] = defaultdict(deque)


def _throttled(key: str) -> bool:
    """Too many failed sign-ins from this address in the last WINDOW_SECONDS (per process)."""
    failures = _failures.get(key)
    if failures is None:
        return False
    cutoff = time.monotonic() - WINDOW_SECONDS
    while failures and failures[0] < cutoff:
        failures.popleft()
    if not failures:
        del _failures[key]
    return len(failures) >= MAX_FAILURES


@router.get("/login")
def login_page(request: Request, next: str | None = None):
    user = current_user(request)
    if user:
        return RedirectResponse(user.home, status_code=303)
    return render(request, "login.html", demo=DEMO_ACCOUNTS, next=safe_path(next), email="")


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
        return render(request, "login.html", 401, demo=DEMO_ACCOUNTS, next=safe_path(next), email=email,
                      error="That email and password don't match an account.")
    user = User(*row[:4])
    request.session.clear()                       # new session on sign-in
    request.session.update(user_id=user.user_id, role=user.role, name=user.name, customer_id=user.customer_id)
    return RedirectResponse(safe_path(next, user.home), status_code=303)


@router.post("/logout", dependencies=[Depends(check_csrf)])
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)
