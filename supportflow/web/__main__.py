"""python -m supportflow.web [--port 8000] [--reload]: run the app locally on 127.0.0.1."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m supportflow.web")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()
    uvicorn.run("supportflow.web.app:create_app", factory=True, host="127.0.0.1", port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
