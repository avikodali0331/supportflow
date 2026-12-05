"""python -m supportflow.ai check | embed [--policies] [--tickets] [--limit N] | chat --customer ID | copy --to-env NAME

  check   one tiny call to each configured model (needs GOOGLE_API_KEY in .env)
  embed   fill policy_embeddings / ticket_embeddings (resumable)
  chat    talk to the assistant in the terminal as a customer (writes real tickets)
  copy    give another database (its URL in the named environment variable) the vectors already
          computed here, matched by text, so it needs no Gemini calls
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from supportflow import config
from supportflow.db import connect

from . import (CallContext, ChatAgent, GeminiLLM, LLMError, Turn, chat_model, copy_embeddings, embed_model,
               embed_policies,
               embed_tickets, fast_model)


def check() -> int:
    try:
        llm = GeminiLLM()
    except LLMError as exc:
        print(f"not configured: {exc}")
        return 1
    ok = True
    for model in (chat_model(), fast_model()):
        try:
            reply = llm.generate(CallContext("intent"), model=model, system="Answer with one word.",
                                 turns=[Turn("user", "Say ready.")])
            print(f"{model}: ok ({reply.text.strip()[:20]!r}, {reply.input_tokens} in / {reply.output_tokens} out)")
        except LLMError as exc:
            ok = False
            print(f"{model}: FAILED {exc}")
    try:
        [v] = llm.embed(CallContext("embedding"), ["damaged headphones"], task="RETRIEVAL_QUERY")
        print(f"{embed_model()}: ok ({len(v)} dimensions)")
    except LLMError as exc:
        ok = False
        print(f"{embed_model()}: FAILED {exc}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m supportflow.ai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    e = sub.add_parser("embed")
    e.add_argument("--policies", action="store_true")
    e.add_argument("--tickets", action="store_true")
    e.add_argument("--limit", type=int)
    c = sub.add_parser("chat")
    c.add_argument("--customer", type=int, required=True)
    cp = sub.add_parser("copy", help="copy embeddings from DATABASE_URL to another database, by text")
    cp.add_argument("--to-env", required=True, metavar="NAME",
                    help="environment variable (or .env entry) holding the target database URL")
    args = ap.parse_args(argv)

    if args.cmd == "check":
        return check()
    if args.cmd == "copy":
        target_url = config.url_from_env(args.to_env)
        with connect() as source, connect(target_url) as target:
            done = copy_embeddings(source, target)
        print(f"copied to {config.describe(target_url)}: {done['policies']} of {done['policy_versions']} "
              f"policy versions, {done['tickets']:,} of {done['tickets_with_text']:,} tickets")
        return 0
    llm = GeminiLLM()
    with connect() as conn:
        if args.cmd == "embed":
            if args.policies or not args.tickets:
                print(f"policies embedded: {embed_policies(conn, llm)}")
            if args.tickets:
                print(f"tickets embedded: {embed_tickets(conn, llm, limit=args.limit):,}")
            return 0
        agent, conversation = ChatAgent(conn, llm, args.customer), None
        print("Type a message (empty line to quit).")
        while (text := input("you> ").strip()):
            reply = agent.respond(conversation, text)
            conversation = reply.conversation_id
            for call in reply.tool_calls:
                print(f"  [{call['name']}({call['args']})]")
            print(f"assistant> {reply.text}")
            if reply.proposal:               # the terminal stands in for the chat page's button
                print(f"  {reply.proposal}")
                if input("confirm? [y/N] ").strip().lower() == "y":
                    attest = reply.proposal.get("request_type") == "return" and \
                        input("unused and in its original packaging? [y/N] ").strip().lower() == "y"
                    done = agent.confirm(reply.message_id, item_unused=attest, original_packaging=attest)
                    print(f"assistant> {done.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
