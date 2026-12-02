"""Scale benchmark: page queries, indexes, vector search, page loads and decisions at 10K/100K/1M.

Run against benchmark copies built with `python -m supportflow.data build --scale ...`, never
the app's own database. Results go to docs/scale/; the write-up is docs/scale-report.md.
"""
