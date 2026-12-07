"""The language-model boundary: one small interface, a Gemini implementation and a fake.

Everything else in `supportflow.ai` talks to `LLM`, never to the SDK, so tests run without
a key or network, and the provider could change in one file.

Models (override in .env; checked against Google's models and deprecations pages on
2026-12-01, the day gemini-2.5-flash was shut down):
  GEMINI_MODEL        gemini-3.8-flash       chat agent turns (tool calling)
  GEMINI_FAST_MODEL   gemini-3.5-flash-lite  intent reading, escalation summaries
  GEMINI_EMBED_MODEL  gemini-embedding-2     768-dimension embeddings (policies vector(768), tickets halfvec(768))
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import psycopg
from pydantic import BaseModel

from supportflow import clock

EMBED_DIM = 768
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def chat_model() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def fast_model() -> str:
    return os.environ.get("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")


def embed_model() -> str:
    return os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-2")


def thinking_level() -> str:
    """Gemini 3 thinking level. LOW keeps a chat turn to about a second per call; the model
    only picks tools and words replies, the rules engine does the reasoning that matters."""
    return os.environ.get("GEMINI_THINKING_LEVEL", "low").upper()


class LLMError(Exception):
    """The model could not be reached or returned something unusable. Callers fall back."""


# --------------------------------------------------------------------------- neutral types


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]           # JSON schema of the arguments

    @classmethod
    def of(cls, name: str, args: type[BaseModel]) -> ToolSpec:
        """A tool whose arguments are a Pydantic model: its docstring is the description the
        model reads, its fields the schema, and the same model validates what comes back."""
        return cls(name, " ".join((args.__doc__ or "").split()), json_schema(args))


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema sent to the model for a Pydantic model: Pydantic's own, without the
    titles it gives every field and the class docstring (sent once, as the tool description).
    Both cost tokens on every call and tell the model nothing the field names don't."""
    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    schema = strip(model.model_json_schema())
    schema.pop("description", None)
    return schema


@dataclass(frozen=True)
class Turn:
    """One entry of a conversation sent to the model."""
    role: str                             # 'user', 'model' or 'tool'
    text: str | None = None
    calls: tuple[ToolCall, ...] = ()      # role='model': the tools it asked for
    results: tuple[tuple[str, dict], ...] = ()   # role='tool': (tool name, result)
    raw: Any = field(default=None, compare=False, repr=False)   # the provider's own reply, sent back as is


@dataclass(frozen=True)
class Reply:
    text: str
    calls: tuple[ToolCall, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    # The provider's reply content. Gemini 3 requires tool calls to be sent back with their
    # thought signatures, so the agent returns this object instead of rebuilding the calls.
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class CallContext:
    """Where a call is logged (llm_calls). conn=None skips logging."""
    purpose: str                          # intent, agent_turn, summary, embedding
    conn: psycopg.Connection | None = None
    conversation_id: int | None = None
    ticket_id: int | None = None


class LLM(Protocol):
    def generate(self, ctx: CallContext, *, model: str, system: str, turns: list[Turn],
                 tools: list[ToolSpec] | None = None, json_schema: dict | None = None) -> Reply: ...

    def embed(self, ctx: CallContext, texts: list[str], *, task: str) -> list[list[float]]: ...


def normalize(vector: list[float]) -> list[float]:
    """Unit length, so cosine distance in pgvector equals 1 - dot product. Google notes
    that embeddings truncated below the full size are not normalized."""
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def log_call(ctx: CallContext, model: str, started: float, *, ok: bool, error: str | None = None,
             input_tokens: int | None = None, output_tokens: int | None = None) -> None:
    if ctx.conn is None:
        return
    ctx.conn.execute("""
        INSERT INTO llm_calls (created_at, purpose, model, conversation_id, ticket_id, latency_ms,
                               input_tokens, output_tokens, ok, error)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (clock.now(), ctx.purpose, model, ctx.conversation_id, ctx.ticket_id,
         int((time.perf_counter() - started) * 1000), input_tokens, output_tokens, ok,
         (error or "")[:500] or None))


# --------------------------------------------------------------------------- Gemini


class GeminiLLM:
    """google-genai implementation. Automatic function calling is off: the app runs every
    tool itself, bound to the signed-in customer, and decides what the model may see.

    The SDK is imported inside the methods: it takes over a second to load, and the tests,
    the benchmark and a web app without a key never need it."""

    def __init__(self, api_key: str | None = None, retries: int = 2):
        from google import genai
        key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        # A key pasted into a hosting dashboard often brings quotes or a trailing newline.
        key = (key or "").strip().strip("\"'").strip()
        if not key:
            raise LLMError("GOOGLE_API_KEY is not set")
        self.client = genai.Client(api_key=key)
        self.retries = retries

    def _with_retries(self, fn: Callable[[], Any]) -> Any:
        from google.genai import errors
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except errors.APIError as exc:
                if getattr(exc, "code", None) not in RETRYABLE_STATUS or attempt == self.retries:
                    raise LLMError(f"Gemini API error {getattr(exc, 'code', '?')}: {exc}") from exc
                time.sleep(1.5 * 2 ** attempt)
            except Exception as exc:   # network errors and the like
                if attempt == self.retries:
                    raise LLMError(str(exc)) from exc
                time.sleep(1.5 * 2 ** attempt)

    def generate(self, ctx: CallContext, *, model: str, system: str, turns: list[Turn],
                 tools: list[ToolSpec] | None = None, json_schema: dict | None = None) -> Reply:
        from google.genai import types
        contents = []
        for t in turns:
            if t.role == "model" and t.raw is not None:
                contents.append(t.raw)
            elif t.role == "tool":
                contents.append(types.Content(role="user", parts=[
                    types.Part.from_function_response(name=n, response=r) for n, r in t.results]))
            elif t.calls:
                contents.append(types.Content(role="model", parts=(
                    [types.Part.from_text(text=t.text)] if t.text else []) + [
                    types.Part(function_call=types.FunctionCall(name=c.name, args=c.args)) for c in t.calls]))
            else:
                contents.append(types.Content(role=t.role, parts=[types.Part.from_text(text=t.text or "")]))
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level()),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        if tools:
            config.tools = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=s.name, description=s.description,
                                          parameters_json_schema=s.parameters) for s in tools])]
        if json_schema:
            config.response_mime_type = "application/json"
            config.response_json_schema = json_schema

        started = time.perf_counter()
        try:
            response = self._with_retries(lambda: self.client.models.generate_content(
                model=model, contents=contents, config=config))
        except LLMError as exc:
            log_call(ctx, model, started, ok=False, error=str(exc))
            raise
        usage = response.usage_metadata
        calls = tuple(ToolCall(fc.name, dict(fc.args or {})) for fc in (response.function_calls or []))
        # Join the text parts ourselves: response.text warns when the reply also has tool calls.
        parts = (response.candidates[0].content.parts or []) if response.candidates and \
            response.candidates[0].content else []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        reply = Reply(text, calls, getattr(usage, "prompt_token_count", None),
                      getattr(usage, "candidates_token_count", None),
                      raw=response.candidates[0].content if response.candidates else None)
        log_call(ctx, model, started, ok=True, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        return reply

    def embed(self, ctx: CallContext, texts: list[str], *, task: str) -> list[list[float]]:
        from google.genai import types
        model = embed_model()
        started = time.perf_counter()
        try:
            # One Content per text: gemini-embedding-2 treats a plain list of strings as the
            # parts of ONE input and returns a single embedding for all of them.
            result = self._with_retries(lambda: self.client.models.embed_content(
                model=model, contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in texts],
                config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM, task_type=task)))
        except LLMError as exc:
            log_call(ctx, model, started, ok=False, error=str(exc))
            raise
        vectors = [normalize(list(e.values)) for e in result.embeddings or []]
        if len(vectors) != len(texts) or any(len(v) != EMBED_DIM for v in vectors):
            error = f"asked for {len(texts)} embeddings of {EMBED_DIM}, got {len(vectors)}"
            log_call(ctx, model, started, ok=False, error=error)
            raise LLMError(error)
        log_call(ctx, model, started, ok=True)
        return vectors


# --------------------------------------------------------------------------- fake


@dataclass
class FakeLLM:
    """Scripted model for tests and keyless development.

    `replies` are returned in order by `generate` (a callable receives the turns and returns
    a Reply). `embed` hashes words into a fixed-size vector, so texts sharing words are close.
    """
    replies: list[Reply | Callable[[list[Turn]], Reply]] = field(default_factory=list)
    seen: list[dict] = field(default_factory=list)
    fail: bool = False

    def generate(self, ctx: CallContext, *, model: str, system: str, turns: list[Turn],
                 tools: list[ToolSpec] | None = None, json_schema: dict | None = None) -> Reply:
        started = time.perf_counter()
        self.seen.append({"purpose": ctx.purpose, "system": system, "turns": list(turns),
                          "tools": [t.name for t in tools or []], "json_schema": json_schema})
        if self.fail or not self.replies:
            log_call(ctx, model, started, ok=False, error="fake failure")
            raise LLMError("fake failure")
        nxt = self.replies.pop(0)
        reply = nxt(turns) if callable(nxt) else nxt
        log_call(ctx, model, started, ok=True, input_tokens=10, output_tokens=5)
        return reply

    def embed(self, ctx: CallContext, texts: list[str], *, task: str) -> list[list[float]]:
        if self.fail:
            raise LLMError("fake failure")
        out = []
        for text in texts:
            v = [0.0] * EMBED_DIM
            for word in text.lower().replace(".", " ").replace(",", " ").split():
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                v[h % EMBED_DIM] += 1.0
            out.append(normalize(v))
        return out


def fake_json(obj: dict) -> Reply:
    return Reply(json.dumps(obj))
