"""The SupportFlow web app: FastAPI + Jinja, raw SQL through a psycopg connection pool.

Run locally:  .venv/Scripts/python -m supportflow.web          (http://127.0.0.1:8000)
On Render:    uvicorn supportflow.web.app:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips '*'
              (render.yaml; the proxy flags give the login throttle each visitor's own IP)
"""

from __future__ import annotations

import logging
import os
import secrets
from contextlib import asynccontextmanager
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import ConnectionPool
from starlette.exceptions import HTTPException
from starlette.middleware.sessions import SessionMiddleware

from supportflow import config, db
from supportflow.ai import LLM, default_llm
from supportflow.decisions import InvalidState, NotAllowed, NotFound

from .deps import Forbidden, LoginRequired, current_user, render
from .paths import STATIC
from .views import about, agent, auth, chat, customer, manager

log = logging.getLogger("supportflow.web")

# Scripts only from this site (no inline scripts); styles may be inline (style attributes) and
# load the monospace font from Google Fonts. The JSON data block in chat.html is not a script.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; object-src 'none'; "
       "base-uri 'self'; form-action 'self'; frame-ancestors 'none'")


def is_production() -> bool:
    return os.environ.get("SUPPORTFLOW_ENV", "").lower() == "production"


def create_app(database_url: str | None = None, llm: LLM | None | str = "default",
               secret_key: str | None = None) -> FastAPI:
    """`llm='default'` uses Gemini when GOOGLE_API_KEY is set; tests pass a FakeLLM or None."""
    secret = secret_key or os.environ.get("SUPPORTFLOW_SECRET_KEY")
    if not secret:
        if is_production():
            raise RuntimeError("Set SUPPORTFLOW_SECRET_KEY in production (sessions are signed with it).")
        secret = secrets.token_urlsafe(32)
        log.warning("SUPPORTFLOW_SECRET_KEY not set: using a random key, sessions end on restart")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = ConnectionPool(database_url or config.database_url(), min_size=1,
                              max_size=int(os.environ.get("SUPPORTFLOW_POOL_SIZE", "5")),
                              kwargs={"autocommit": True}, configure=db.set_time_zone,
                              check=ConnectionPool.check_connection, open=False)
        pool.open(wait=True, timeout=30)
        app.state.pool = pool
        app.state.llm = default_llm() if llm == "default" else llm
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="SupportFlow", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(SessionMiddleware, secret_key=secret, session_cookie="supportflow",
                       max_age=8 * 3600, same_site="lax", https_only=is_production())
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    for module in (auth, customer, chat, agent, manager, about):
        app.include_router(module.router)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("Content-Security-Policy", CSP)
        return response

    @app.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
    def healthz():
        with app.state.pool.connection() as conn:
            conn.execute("SELECT 1")
        return PlainTextResponse("ok")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def home(request: Request):
        user = current_user(request)
        return RedirectResponse(user.home if user else "/login", status_code=303)

    @app.exception_handler(LoginRequired)
    async def login_required(request: Request, exc: LoginRequired):
        return RedirectResponse(f"/login?next={quote(request.url.path)}", status_code=303)

    @app.exception_handler(Forbidden)
    async def forbidden(request: Request, exc: Forbidden):
        return render(request, "error.html", 403, title="Not available",
                      message="This page is for a different role. Sign in with that account to see it.")

    @app.exception_handler(NotFound)
    async def not_found(request: Request, exc: NotFound):
        return render(request, "error.html", 404, title="Not found", message="We couldn't find that page.")

    @app.exception_handler(NotAllowed)
    async def not_allowed(request: Request, exc: NotAllowed):
        return render(request, "error.html", 403, title="Not allowed", message=str(exc))

    @app.exception_handler(InvalidState)
    async def invalid_state(request: Request, exc: InvalidState):
        return render(request, "error.html", 409, title="Already changed",
                      message=f"Something changed while the page was open: {exc}. Reload to see the latest.")

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        """A form or JSON body missing a field the page always sends (a hand-made request)."""
        if request.headers.get("accept", "").startswith("application/json") or request.url.path.startswith("/chat/"):
            return JSONResponse({"error": "The request was missing something. Reload the page and try again."}, 422)
        return render(request, "error.html", 422, title="Something was missing",
                      message="The form was missing something. Go back, reload the page and try again.")

    # Starlette's HTTPException, so unknown URLs (raised by the router, not by our code) get the page too.
    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if request.headers.get("accept", "").startswith("application/json"):
            return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
        title = {404: "Not found", 403: "Not allowed", 429: "Too many attempts"}.get(exc.status_code, "Something went wrong")
        message = exc.detail if exc.status_code != 404 else "We couldn't find that page."
        return render(request, "error.html", exc.status_code, title=title, message=message)

    return app


def __getattr__(name: str):
    # `uvicorn supportflow.web.app:app` builds the app on first access, not at import time,
    # so tests can import this module without a database.
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
