"""Request plumbing: database connections, the signed-in user, role checks, CSRF, rendering."""

from __future__ import annotations

import hmac
import secrets
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import urlsplit

import psycopg
from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates

from supportflow import clock

from . import format as fmt
from .paths import TEMPLATES


@dataclass(frozen=True)
class User:
    user_id: int
    role: str            # customer, agent, manager
    name: str
    customer_id: int | None

    @property
    def home(self) -> str:
        return {"customer": "/orders", "agent": "/agent/queue", "manager": "/manager/policies"}[self.role]


class LoginRequired(Exception):
    pass


class Forbidden(Exception):
    pass


templates = Jinja2Templates(directory=str(TEMPLATES))
fmt.install(templates.env)


def db(request: Request) -> Iterator[psycopg.Connection]:
    """One pooled autocommit connection per request (the decision service needs autocommit)."""
    with request.app.state.pool.connection() as conn:
        yield conn


def current_user(request: Request) -> User | None:
    s = request.session
    if "user_id" not in s:
        return None
    return User(s["user_id"], s["role"], s["name"], s.get("customer_id"))


def require(*roles: str):
    def dependency(request: Request) -> User:
        user = current_user(request)
        if user is None:
            raise LoginRequired()
        if roles and user.role not in roles:
            raise Forbidden()
        return user
    return Depends(dependency)


def csrf_token(request: Request) -> str:
    token = request.session.get("csrf")
    if not token:
        token = request.session["csrf"] = secrets.token_urlsafe(24)
    return token


async def check_csrf(request: Request) -> None:
    """Every POST carries the session's token, in the form (`csrf`) or a header (fetch calls)."""
    sent = request.headers.get("x-csrf-token")
    if sent is None:
        sent = (await request.form()).get("csrf")
    expected = request.session.get("csrf")
    if not expected or not sent or not hmac.compare_digest(str(sent), expected):
        raise HTTPException(403, "Your session expired. Reload the page and try again.")


# Shared route dependencies: who may open a page, and the token check every POST route lists.
CUSTOMER = require("customer")
STAFF = require("agent", "manager")
MANAGER = require("manager")
CSRF = [Depends(check_csrf)]


def safe_path(target: str | None, default: str | None = None) -> str | None:
    """`target` if it is a path on this site, else `default` (for redirects taken from a form or URL).

    Rejects other hosts in every spelling a browser accepts: //host, /\\host, and absolute URLs.
    """
    if not target or not target.startswith("/") or "\\" in target:
        return default
    parts = urlsplit(target)
    return default if parts.scheme or parts.netloc else target


def flash(request: Request, message: str, kind: str = "ok") -> None:
    request.session.setdefault("flash", []).append([kind, message])


def render(request: Request, template: str, status_code: int = 200, **context):
    context.update(user=current_user(request), csrf=csrf_token(request),
                   flashes=request.session.pop("flash", []), today=clock.today(),
                   path=request.url.path)
    return templates.TemplateResponse(request, template, context, status_code=status_code)
