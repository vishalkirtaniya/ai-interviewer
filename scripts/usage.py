import argparse

from ai_interviewer.config import settings
from ai_interviewer.store import Store


def main() -> None:
    ap = argparse.ArgumentParser(description="Show LLM calls, tokens and latency for a round")
    ap.add_argument("round_id")
    u = Store().usage(ap.parse_args().round_id)
    print(f"{u.scope}: {u.calls} of {settings.ROUND_CALL_BUDGET} calls, {u.errors} failed")
    print(f"tokens: {u.total_tokens} of {settings.ROUND_TOKEN_BUDGET}", end="")
    print(f" ({u.estimated_calls} calls estimated)" if u.estimated_calls else "")
    for r in u.by_role:
        print(
            f"  {r.role:<10} calls={r.calls:<3} errors={r.errors:<2} "
            f"tokens={r.prompt_tokens + r.completion_tokens:<7} avg={r.avg_latency_ms} ms"
        )


if __name__ == "__main__":
    main()
