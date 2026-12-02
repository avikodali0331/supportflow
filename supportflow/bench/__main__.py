"""python -m supportflow.bench run --url URL --label 10k [--only vector,sizes,cases,variants,pages,writes]
python -m supportflow.bench report        # docs/scale/tables.md from every label's CSVs
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

from supportflow import config, db

from . import pages, report, vector, writes
from .run import Bench

SECTIONS = ["vector", "sizes", "cases", "variants", "pages", "writes"]   # vector first: it loads the embeddings
OUT = config.REPO_ROOT / "docs" / "scale"


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m supportflow.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    target = r.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="a benchmark copy, never the app's own database")
    target.add_argument("--url-env", metavar="NAME", help="read the URL from this environment variable / .env entry")
    r.add_argument("--label", required=True, help="10k, 100k, 1m ...")
    r.add_argument("--only", default=",".join(SECTIONS))
    r.add_argument("--runs", type=int, default=15)
    r.add_argument("--out", type=Path, default=OUT)
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.cmd == "report":
        path = report.write(args.out)
        print(f"wrote {path}")
        return
    if args.url_env:
        args.url = config.url_from_env(args.url_env)
    if args.url == config.database_url():
        raise SystemExit("--url is the app's own database; benchmark a copy (see docs/scale-report.md)")
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    if not config.is_local_database(args.url):
        # A hosted database is the live app's: measure it, never change it.
        skipped = [s for s in only if s in ("vector", "variants", "writes")]
        only = [s for s in only if s not in skipped]
        if skipped:
            print(f"not local: skipping {', '.join(skipped)} (they change the database)")
    bench = Bench(args.url, args.label, args.out, runs=args.runs)
    meta_path = bench.dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    with db.connect(args.url) as conn:
        meta.update(
            label=args.label, ran_at=datetime.now().isoformat(timespec="seconds"),
            postgres=conn.execute("SHOW server_version").fetchone()[0],
            pgvector=conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0],
            settings=dict(conn.execute("""SELECT name, current_setting(name) FROM pg_settings
                WHERE name IN ('shared_buffers', 'work_mem', 'effective_cache_size', 'random_page_cost',
                               'max_parallel_workers_per_gather', 'jit')""").fetchall()),
            client=f"{platform.system()} {platform.release()}, Python {platform.python_version()}",
            demo_now=str(config.demo_date()))
    for section in SECTIONS:
        if section not in only:
            continue
        print(f"[{args.label}] {section}")
        if section == "vector":
            rows, facts = vector.run(args.url, args.label)
            bench.write_csv("vector.csv", rows)
            meta["vector"] = facts
        elif section == "pages":
            with bench.connect() as conn:
                bench.write_csv("pages.csv", pages.run(args.url, args.label, bench.context(conn)))
        elif section == "writes":
            bench.write_csv("writes.csv", writes.run(args.url, args.label))
        else:
            getattr(bench, section)()
        if bench.ctx:
            meta["parameters"] = {k: str(v) for k, v in bench.ctx.items()}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
