"""Seed rows for policies, their first versions and the precedence rules."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def build(seed_path: Path) -> dict[str, pd.DataFrame]:
    corpus = json.loads(seed_path.read_text(encoding="utf-8"))
    policies = pd.DataFrame([{"policy_id": i, "code": p["code"], "title": p["title"]}
                             for i, p in enumerate(corpus["policies"], start=1)])
    versions = pd.DataFrame([{"policy_version_id": i, "policy_id": i, "version": 1, "body": p["body"],
                              "params": json.dumps(p["params"]), "is_active": True}
                             for i, p in enumerate(corpus["policies"], start=1)])
    id_by_code = dict(zip(policies["code"], policies["policy_id"]))
    precedence = pd.DataFrame([{"precedence_id": i, "policy_id": id_by_code[r["policy"]],
                                "over_policy_id": id_by_code[r["over"]], "scope": r["scope"],
                                "resolution": r["resolution"], "note": r["note"], "is_active": True}
                               for i, r in enumerate(corpus["precedence"], start=1)])
    return {"policies": policies, "policy_versions": versions, "policy_precedence": precedence}
