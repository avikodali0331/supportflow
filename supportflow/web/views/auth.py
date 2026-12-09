"""Sign in and out. Passwords are scrypt hashes (supportflow/security.py)."""

from __future__ import annotations

import random
import time
from collections import defaultdict, deque

import psycopg
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from supportflow.security import verify_password

from ..deps import User, check_csrf, current_user, db, render, safe_path

router = APIRouter()

# Staff accounts offered on the sign-in page. Customers pick a class account instead (below).
DEMO_ACCOUNTS = [
    ("Support agent", "Rafael Lima", "rafael.lima@supportflow.test", "works the escalation queue"),
    ("Manager", "Ana Costa", "ana.costa@supportflow.test", "edits policies and reviews decisions"),
]
# Kept for the class presentation, so the sign-in page never offers it.
PRESENTER_EMAIL = "mariana.souza@supportflow.test"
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


def class_accounts(conn: psycopg.Connection) -> list[tuple[str, str]]:
    """(name, email) of every demo customer account except the presenter's."""
    return conn.execute("""SELECT display_name, email FROM app_users
                           WHERE role = 'customer' AND lower(email) <> %s ORDER BY display_name""",
                        (PRESENTER_EMAIL,)).fetchall()


def _login_page(request: Request, conn: psycopg.Connection, status: int = 200, **kw):
    accounts = class_accounts(conn)
    # A random preselection spreads classmates over the accounts instead of all taking the first.
    suggested = random.choice(accounts)[1] if accounts else None
    return render(request, "login.html", status, demo=DEMO_ACCOUNTS, class_accounts=accounts,
                  suggested=suggested, **kw)


@router.get("/login")
def login_page(request: Request, next: str | None = None, conn: psycopg.Connection = Depends(db)):
    user = current_user(request)
    if user:
        return RedirectResponse(user.home, status_code=303)
    return _login_page(request, conn, next=safe_path(next), email="")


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
        return _login_page(request, conn, 401, next=safe_path(next), email=email,
                           error="That email and password don't match an account.")
    user = User(*row[:4])
    request.session.clear()                       # new session on sign-in
    request.session.update(user_id=user.user_id, role=user.role, name=user.name, customer_id=user.customer_id)
    return RedirectResponse(safe_path(next, user.home), status_code=303)


@router.post("/logout", dependencies=[Depends(check_csrf)])
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)
