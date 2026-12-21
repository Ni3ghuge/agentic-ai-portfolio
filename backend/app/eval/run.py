"""Run evaluations from the terminal:

    python -m app.eval.run              all suites
    python -m app.eval.run retrieval    one suite (retrieval needs no API key)

Exits with code 1 if any question fails or errors, so CI could use it as a quality gate.
"""

import asyncio
import sys

from app.agent.seed import create_sales_db
from app.deps import sales_db_path
from app.eval.suites import SUITES, run_suite


async def main(names: list[str]) -> int:
    create_sales_db(sales_db_path())
    problems = 0
    for name in names:
        print(f"\n=== {name} ===")
        async for e in run_suite(name):
            if e["type"] == "case":
                print(f"{e['status'].upper():5} {e['ms']:>6} ms  {e['question']}")
                if e["status"] != "pass":
                    print(f"        expected: {e['expected']}\n        actual:   {e['actual']}")
            elif e["type"] == "comparison":
                print(f"\n{'Method':22}{'Recall@1':>10}{'Recall@4':>10}{'MRR':>8}")
                for r in e["rows"]:
                    print(f"{r['method']:22}{r['recall_at_1']:>10.0%}{r['recall_at_4']:>10.0%}{r['mrr']:>8.2f}")
            elif e["type"] == "done":
                problems += e["fail"] + e["error"]
                score = "n/a" if e["score"] is None else f"{e['score']:.0%}"
                print(f"\nScore {score}: {e['pass']} passed, {e['fail']} failed, {e['error']} errors")
    return 1 if problems else 0


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(SUITES)
    if unknown := set(chosen) - set(SUITES):
        sys.exit(f"Unknown suite: {', '.join(unknown)}. Choose from: {', '.join(SUITES)}")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows terminals may default to another encoding
    sys.exit(asyncio.run(main(chosen)))
