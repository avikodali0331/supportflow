"""Embeddings in PostgreSQL with pgvector: policy search and similar past tickets.

- Policy versions are embedded once, when created (`embed_policies`). Ten rows: an exact
  scan is faster than any index, so policy_embeddings has none.
- Ticket request texts are embedded in batches (`embed_tickets`), resumable: only tickets
  without an embedding for the current model are sent. `similar_tickets` uses the HNSW index
  on ticket_embeddings (cosine distance).
- Vectors are normalized to unit length, so cosine similarity = 1 - (a <=> b).

Without an API key, policy search falls back to keyword overlap over the ten policies, so the
app keeps working; similar-ticket search needs embeddings.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import psycopg

from .llm import LLM, CallContext, LLMError, embed_model

BATCH = 100
STOPWORDS = set("a an and are as at be but by can do for from has have i if in is it its my of on or "
                "so that the their this to was what when where which who will with you your".split())

# Customer words -> words the policies use. Only for the no-key keyword fallback.
SYNONYMS = {
    "damaged": "broken cracked shattered defective faulty dented scratched torn smashed",
    "electronics": "headphones phone laptop tablet speaker camera charger television console",
    "holiday": "christmas thanksgiving december gift",
    "perishable": "chocolate food flowers cake",
    "lost": "missing never",
    "delivered": "stolen porch neighbor",
    "refund": "money back reimburse",
    "status": "where track tracking shipped",
}
EXPANSIONS = {w: target for target, ws in SYNONYMS.items() for w in ws.split()}


def vector_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


@dataclass(frozen=True)
class PolicyHit:
    code: str
    title: str
    policy_version_id: int
    body: str
    score: float
    method: str          # 'vector' or 'keyword'


@dataclass(frozen=True)
class SimilarTicket:
    ticket_id: int
    intent: str
    status: str
    outcome: str | None
    similarity: float


# --------------------------------------------------------------------------- policies


def embed_policies(conn: psycopg.Connection, llm: LLM) -> int:
    """Embed every active policy version that has no embedding for the current model."""
    model = embed_model()
    rows = conn.execute("""
        SELECT v.policy_version_id, p.code, p.title, v.body
        FROM policy_versions v JOIN policies p USING (policy_id)
        WHERE v.is_active AND NOT EXISTS (
            SELECT 1 FROM policy_embeddings e WHERE e.policy_version_id = v.policy_version_id AND e.model = %s)
        ORDER BY p.code""", (model,)).fetchall()
    if not rows:
        return 0
    vectors = llm.embed(CallContext("embedding", conn), [f"{code} {title}. {body}" for _, code, title, body in rows],
                        task="RETRIEVAL_DOCUMENT")
    with conn.transaction():
        for (version_id, *_), v in zip(rows, vectors):
            conn.execute("""
                INSERT INTO policy_embeddings (policy_version_id, model, embedding) VALUES (%s, %s, %s::vector)
                ON CONFLICT (policy_version_id) DO UPDATE SET model = EXCLUDED.model,
                    embedding = EXCLUDED.embedding, created_at = now()""", (version_id, model, vector_literal(v)))
    return len(rows)


def search_policies(conn: psycopg.Connection, llm: LLM | None, question: str, k: int = 3,
                    ctx: CallContext | None = None) -> list[PolicyHit]:
    """The k active policies closest to the question (vector search, keyword fallback)."""
    model = embed_model()
    has_vectors = conn.execute("SELECT EXISTS (SELECT 1 FROM policy_embeddings WHERE model = %s)",
                               (model,)).fetchone()[0]
    if llm is not None and has_vectors:
        try:
            [q] = llm.embed(ctx or CallContext("embedding", conn), [question], task="RETRIEVAL_QUERY")
            rows = conn.execute("""
                SELECT p.code, p.title, v.policy_version_id, v.body, 1 - (e.embedding <=> %s::vector)
                FROM policy_embeddings e
                JOIN policy_versions v USING (policy_version_id)
                JOIN policies p USING (policy_id)
                WHERE v.is_active AND e.model = %s
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s""", (vector_literal(q), model, vector_literal(q), k)).fetchall()
            return [PolicyHit(*r[:4], round(float(r[4]), 3), "vector") for r in rows]
        except LLMError:
            pass
    return keyword_policies(conn, question, k)


def stem(word: str) -> str:
    """Crude suffix stripping so 'returns', 'returned' and 'return' match."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def words(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def keyword_policies(conn: psycopg.Connection, question: str, k: int = 3) -> list[PolicyHit]:
    raw = re.findall(r"[a-z]+", question.lower())
    asked = words(question) | words(" ".join(EXPANSIONS[w] for w in raw if w in EXPANSIONS))
    rows = conn.execute("""
        SELECT p.code, p.title, v.policy_version_id, v.body
        FROM policy_versions v JOIN policies p USING (policy_id) WHERE v.is_active""").fetchall()
    scored = []
    for code, title, vid, body in rows:
        text = words(f"{title} {body}")
        overlap = len(asked & text) + 2 * len(asked & words(title))
        scored.append(PolicyHit(code, title, vid, body, round(overlap / (len(asked) or 1), 3), "keyword"))
    return sorted(scored, key=lambda h: (-h.score, h.code))[:k]


# --------------------------------------------------------------------------- tickets


def embed_tickets(conn: psycopg.Connection, llm: LLM, *, limit: int | None = None,
                  pause_on_error: float = 20.0, max_errors: int = 3, progress=print) -> int:
    """Embed request texts of tickets that have none for the current model. Resumable."""
    model = embed_model()
    rows = conn.execute("""
        SELECT t.ticket_id, n.body
        FROM support_tickets t
        JOIN LATERAL (SELECT body FROM ticket_notes WHERE ticket_id = t.ticket_id
                      AND kind = 'customer_request' ORDER BY note_id LIMIT 1) n ON true
        WHERE NOT EXISTS (SELECT 1 FROM ticket_embeddings e WHERE e.ticket_id = t.ticket_id AND e.model = %s)
        ORDER BY t.ticket_id
        LIMIT %s""", (model, limit)).fetchall()
    done, errors = 0, 0
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        unique = sorted({body for _, body in batch})        # history texts repeat; embed each once
        try:
            vectors = dict(zip(unique, llm.embed(CallContext("embedding", conn), unique, task="RETRIEVAL_DOCUMENT")))
        except LLMError as exc:
            errors += 1
            progress(f"  embedding batch failed ({exc}); {'stopping' if errors >= max_errors else 'waiting'}")
            if errors >= max_errors:
                break
            time.sleep(pause_on_error)
            continue
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO ticket_embeddings (ticket_id, model, embedding) VALUES (%s, %s, %s::vector)
                ON CONFLICT (ticket_id) DO UPDATE SET model = EXCLUDED.model,
                    embedding = EXCLUDED.embedding, created_at = now()""",
                [(tid, model, vector_literal(vectors[body])) for tid, body in batch])
        done += len(batch)
        if done % 1000 < BATCH:
            progress(f"  {done:,} / {len(rows):,} tickets embedded")
    return done


def similar_tickets(conn: psycopg.Connection, ticket_id: int, k: int = 5) -> list[SimilarTicket]:
    """Resolved tickets whose request reads most like this one (HNSW index scan)."""
    rows = conn.execute("""
        WITH me AS (SELECT embedding, model FROM ticket_embeddings WHERE ticket_id = %s)
        SELECT e.ticket_id, t.intent::text, t.status::text, t.outcome::text,
               1 - (e.embedding <=> (SELECT embedding FROM me)) AS similarity
        FROM ticket_embeddings e JOIN support_tickets t USING (ticket_id)
        WHERE e.ticket_id <> %s AND e.model = (SELECT model FROM me)
        ORDER BY e.embedding <=> (SELECT embedding FROM me)
        LIMIT %s""", (ticket_id, ticket_id, k)).fetchall()
    return [SimilarTicket(r[0], r[1], r[2], r[3], round(float(r[4]), 3)) for r in rows]
