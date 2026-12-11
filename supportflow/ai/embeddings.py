"""Embeddings in PostgreSQL with pgvector: policy search and similar past tickets.

- Policy versions are embedded once, when created (`embed_policies`). One row per version
  (ten at build time): an exact scan is faster than any index, so policy_embeddings has none.
- Ticket request texts are embedded in batches (`embed_tickets`), resumable: only tickets
  without an embedding for the current model are sent.
- `similar_tickets` scans ticket_embeddings exactly, over tickets of the same request type,
  and groups tickets with the same wording. There is no HNSW index: the generated history
  repeats texts (one wording appears 485 times), and that many identical vectors break the
  HNSW graph (it returned too few rows and missed the nearest wordings). Ticket vectors are
  halfvec, small enough to stay in the row. At 1M orders the search takes 5-20 ms.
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
    """Decided past tickets that share one wording, with how they were decided."""
    ticket_id: int          # the most recent ticket with this wording
    intent: str
    status: str
    outcome: str | None     # that ticket's outcome
    similarity: float
    tickets: int = 1        # decided tickets with this exact wording
    approved: int = 0
    denied: int = 0
    by_agents: int = 0
    text: str = ""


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


# Shown on the decision trace page as the search that ran.
POLICY_SEARCH_SQL = """SELECT p.code, p.title, v.policy_version_id, v.body, 1 - (e.embedding <=> %(q)s::vector)
FROM policy_embeddings e
JOIN policy_versions v USING (policy_version_id)
JOIN policies p USING (policy_id)
WHERE v.is_active AND e.model = %(model)s
ORDER BY e.embedding <=> %(q)s::vector
LIMIT %(k)s"""


def search_policies(conn: psycopg.Connection, llm: LLM | None, question: str, k: int = 3,
                    ctx: CallContext | None = None) -> list[PolicyHit]:
    """The k active policies closest to the question: vector search once every active policy has
    a vector (a version whose embedding failed would otherwise drop out), else keywords."""
    model = embed_model()
    all_indexed = conn.execute("""
        SELECT NOT EXISTS (SELECT 1 FROM policy_versions v WHERE v.is_active AND NOT EXISTS (
            SELECT 1 FROM policy_embeddings e WHERE e.policy_version_id = v.policy_version_id AND e.model = %s))""",
        (model,)).fetchone()[0]
    if llm is not None and all_indexed:
        try:
            [q] = llm.embed(ctx or CallContext("embedding", conn), [question], task="RETRIEVAL_QUERY")
            rows = conn.execute(POLICY_SEARCH_SQL, {"q": vector_literal(q), "model": model, "k": k}).fetchall()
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

# Each ticket's request text: its first customer_request note (later ones are evidence details).
TICKET_TEXTS_SQL = """
SELECT t.ticket_id, n.body FROM support_tickets t
JOIN LATERAL (SELECT body FROM ticket_notes WHERE ticket_id = t.ticket_id AND kind = 'customer_request'
              ORDER BY note_id LIMIT 1) n ON true"""


def embed_tickets(conn: psycopg.Connection, llm: LLM, *, limit: int | None = None,
                  pause_on_error: float = 30.0, max_errors: int = 5, progress=print) -> int:
    """Embed request texts of tickets that have none for the current model. Resumable.

    Generated history repeats texts (about 10K distinct among 20K tickets), so each distinct
    text is embedded once and its vector stored for every ticket that has it.
    """
    model = embed_model()
    rows = conn.execute("""
        SELECT t.ticket_id, t.body FROM (""" + TICKET_TEXTS_SQL + """) t
        WHERE NOT EXISTS (SELECT 1 FROM ticket_embeddings e WHERE e.ticket_id = t.ticket_id AND e.model = %s)
        ORDER BY t.ticket_id
        LIMIT %s""", (model, limit)).fetchall()
    tickets_by_text: dict[str, list[int]] = {}
    for ticket_id, body in rows:
        tickets_by_text.setdefault(body, []).append(ticket_id)
    texts = list(tickets_by_text)
    progress(f"  {len(rows):,} tickets to embed, {len(texts):,} distinct texts")
    done, errors, start = 0, 0, 0
    while start < len(texts):
        batch = texts[start:start + BATCH]
        try:
            vectors = llm.embed(CallContext("embedding", conn), batch, task="RETRIEVAL_DOCUMENT")
        except LLMError as exc:
            errors += 1
            progress(f"  embedding batch failed ({exc}); {'stopping' if errors >= max_errors else 'waiting'}")
            if errors >= max_errors:
                break
            time.sleep(pause_on_error)
            continue                                     # retry the same batch
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO ticket_embeddings (ticket_id, model, embedding) VALUES (%s, %s, %s::halfvec)
                ON CONFLICT (ticket_id) DO UPDATE SET model = EXCLUDED.model,
                    embedding = EXCLUDED.embedding, created_at = now()""",
                [(tid, model, vector_literal(v)) for text, v in zip(batch, vectors) for tid in tickets_by_text[text]])
        done += sum(len(tickets_by_text[t]) for t in batch)
        start += BATCH
        if (start // BATCH) % 10 == 0 or start >= len(texts):
            progress(f"  {done:,} / {len(rows):,} tickets embedded")
    return done


# --------------------------------------------------------------------------- copying


def copy_embeddings(source: psycopg.Connection, target: psycopg.Connection) -> dict:
    """Give the target database's policies and tickets the vectors their texts have in the source.

    A vector depends only on the text and the model, so a freshly built database (for example
    the hosted one) can reuse the embeddings already paid for instead of calling Gemini again.
    Rows the target already has are kept.
    """
    policies = dict(source.execute("""
        SELECT DISTINCT ON (v.body, e.model) v.body, (e.model, e.embedding::text)
        FROM policy_embeddings e JOIN policy_versions v USING (policy_version_id)""").fetchall())
    tickets = dict(source.execute("""
        SELECT DISTINCT ON (t.body) t.body, (e.model, e.embedding::text)
        FROM ticket_embeddings e JOIN (""" + TICKET_TEXTS_SQL + """) t USING (ticket_id)
        ORDER BY t.body, e.ticket_id""").fetchall())
    target_policies = target.execute("SELECT policy_version_id, body FROM policy_versions").fetchall()
    target_tickets = target.execute(TICKET_TEXTS_SQL).fetchall()
    p_rows = [(vid, *policies[body]) for vid, body in target_policies if body in policies]
    t_rows = [(tid, *tickets[body]) for tid, body in target_tickets if body in tickets]
    with target.transaction(), target.cursor() as cur:
        for table, key, rows, kind in (("policy_embeddings", "policy_version_id", p_rows, "vector"),
                                       ("ticket_embeddings", "ticket_id", t_rows, "halfvec")):
            cur.execute(f"CREATE TEMP TABLE copy_{table} ({key} integer, model text, embedding text) ON COMMIT DROP")
            with cur.copy(f"COPY copy_{table} FROM STDIN") as cp:
                for row in rows:
                    cp.write_row(row)
            cur.execute(f"""INSERT INTO {table} ({key}, model, embedding)
                            SELECT {key}, model, embedding::{kind} FROM copy_{table}
                            ON CONFLICT ({key}) DO NOTHING""")
    return dict(policies=len(p_rows), policy_versions=len(target_policies),
                tickets=len(t_rows), tickets_with_text=len(target_tickets))


SIMILAR_TICKETS_SQL = """
WITH me AS (SELECT e.embedding, e.model, t.intent FROM ticket_embeddings e
            JOIN support_tickets t USING (ticket_id) WHERE ticket_id = %(ticket_id)s),
near AS (                              -- same request type only: more relevant, and fewer vectors to read
    SELECT e.ticket_id, e.embedding <=> me.embedding AS distance
    FROM ticket_embeddings e JOIN support_tickets s USING (ticket_id) CROSS JOIN me
    WHERE e.model = me.model AND e.ticket_id <> %(ticket_id)s AND s.intent = me.intent
),
groups AS (
    SELECT n.distance, max(n.ticket_id) AS ticket_id, count(*) AS tickets,
           count(*) FILTER (WHERE t.outcome = 'approved') AS approved,
           count(*) FILTER (WHERE t.outcome = 'denied') AS denied,
           count(*) FILTER (WHERE t.decided_by IS NOT NULL) AS by_agents
    FROM near n JOIN support_tickets t USING (ticket_id)
    WHERE t.status = 'resolved'
    GROUP BY n.distance                -- identical wording, identical vector, identical distance
    ORDER BY n.distance
    LIMIT %(k)s
)
SELECT g.ticket_id, t.intent::text, t.status::text, t.outcome::text, 1 - g.distance,
       g.tickets, g.approved, g.denied, g.by_agents,
       (SELECT body FROM ticket_notes WHERE ticket_id = g.ticket_id AND kind = 'customer_request'
        ORDER BY note_id LIMIT 1)
FROM groups g JOIN support_tickets t USING (ticket_id)
ORDER BY g.distance"""


def similar_tickets(conn: psycopg.Connection, ticket_id: int, k: int = 5) -> list[SimilarTicket]:
    """Decided tickets of the same type whose request reads most like this one, one entry per wording."""
    rows = conn.execute(SIMILAR_TICKETS_SQL, {"ticket_id": ticket_id, "k": k}).fetchall()
    return [SimilarTicket(r[0], r[1], r[2], r[3], round(float(r[4]), 3), *r[5:9], r[9] or "") for r in rows]
