"""Gemini features: intent reading, the chat assistant, escalation summaries and pgvector search.

None of it decides anything. Decisions come from `supportflow.rules` via `supportflow.decisions`.
"""

from .agent import AgentReply, ChatAgent, decision_message
from .embeddings import (PolicyHit, SimilarTicket, copy_embeddings, embed_policies, embed_tickets, keyword_policies,
                         search_policies, similar_tickets)
from .llm import (EMBED_DIM, LLM, CallContext, FakeLLM, GeminiLLM, LLMError, Reply, ToolCall, ToolSpec,
                  Turn, chat_model, embed_model, fake_json, fast_model)
from .reading import Reading, escalation_summary, read_request, summarize_ticket


def default_llm() -> LLM | None:
    """Gemini if a key is configured, else None (callers fall back to forms and keyword search)."""
    try:
        return GeminiLLM()
    except LLMError:
        return None


__all__ = ["AgentReply", "CallContext", "ChatAgent", "EMBED_DIM", "FakeLLM", "GeminiLLM", "LLM", "LLMError",
           "PolicyHit", "Reading", "Reply", "SimilarTicket", "ToolCall", "ToolSpec", "Turn", "chat_model",
           "copy_embeddings", "decision_message", "default_llm", "embed_model", "embed_policies", "embed_tickets",
           "escalation_summary", "fake_json", "fast_model", "keyword_policies", "read_request",
           "search_policies", "similar_tickets", "summarize_ticket"]
