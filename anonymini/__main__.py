"""A single bounded JSON request on stdin. No raw text in errors or logs."""

import argparse
import json
import sys

from .schema import MAX_BYTES, Reject, parse, strict_json


def main() -> int:
    parser = argparse.ArgumentParser(prog="anonymini")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--rules", action="store_true", help="deterministic review draft only")
    choice.add_argument("--adapter", help="path to a local Gemma adapter directory")
    parser.add_argument("--expected-sha256", help="independent digest of adapter.safetensors")
    args = parser.parse_args()
    try:
        from .pipeline import draft

        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise Reject("size")
        view = parse(strict_json(raw))
        detector = None
        if args.rules and args.expected_sha256 is not None:
            raise Reject("incompatible_adapter")
        if args.adapter is not None:
            if not args.adapter.strip():
                raise Reject("incompatible_adapter")
            # Avoid even loading the base for an already ineligible request.
            from .rules import screen_view

            screen_view(view)
            from .model import load

            detector = load(args.adapter, expected_sha256=args.expected_sha256)
        response = draft(view, detector)
    except Reject as exc:
        response = {"status": "abstain", "reason": str(exc)}
    except Exception:
        response = {"status": "abstain", "reason": "unavailable"}
    print(json.dumps(response, ensure_ascii=False))
    return 0 if response["status"] == "review" else 2


if __name__ == "__main__":
    raise SystemExit(main())
