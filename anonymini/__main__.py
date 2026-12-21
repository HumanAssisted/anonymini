"""A single bounded view on stdin. No raw text in errors or logs."""

import argparse
import json
import os
import sys
from contextlib import contextmanager, redirect_stderr, suppress

from .schema import LANGUAGES, MAX_BYTES, MAX_TURNS, Reject, View, parse, strict_json


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error includes untrusted raw tokens and paths.
        raise Reject("arguments")


class _Once(argparse.Action):
    """Never allow a later path, digest or language to override the first."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise Reject("arguments")
        setattr(namespace, self.dest, values)


def _text_view(raw: bytes, language: str) -> View:
    """Keep paragraphs from a single speaker together. Match Rust str::lines."""
    if language not in LANGUAGES:
        raise Reject("language")
    try:
        # Only LF and CRLF delimit turns. Other controls go to the same
        # schema checks as JSON, including a lone CR on the last line.
        lines = raw.decode("utf-8").replace("\r\n", "\n").split("\n")
    except UnicodeError:
        raise Reject("schema") from None
    turns = []
    for line in lines:
        if not line.strip(" "):
            continue
        if len(turns) == MAX_TURNS:
            raise Reject("schema")
        turns.append({"speaker": "A", "text": line})
    return parse({"language": language, "view": "private", "turns": turns})


@contextmanager
def _quiet_dependencies():
    """Single-process CLI only. Native code can write directly to descriptor 2."""
    original = sys.stderr

    def flush_original():
        for stream in (original, sys.__stderr__):
            if stream is not None:
                with suppress(OSError, ValueError):
                    stream.flush()

    flush_original()
    with open(os.devnull, "w", encoding="utf-8", errors="ignore") as sink:
        previous = os.dup(2)
        try:
            inherited = os.get_inheritable(2)
            # Helpers inheriting fd 2 must get /dev/null, never a closed
            # descriptor that a later open could silently reuse.
            os.dup2(sink.fileno(), 2, inheritable=True)
            try:
                with redirect_stderr(sink):
                    yield
            finally:
                try:
                    flush_original()
                finally:
                    os.dup2(previous, 2, inheritable=inherited)
        finally:
            os.close(previous)


def main() -> int:
    parser = _Parser(prog="anonymini", allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--rules", action="store_true", help="deterministic review draft only")
    choice.add_argument("--adapter", action=_Once, help="path to a local Gemma adapter directory")
    parser.add_argument(
        "--expected-sha256", action=_Once, help="independent digest of adapter.safetensors"
    )
    parser.add_argument(
        "--text",
        action=_Once,
        metavar="en|sv|es",
        help="read one private speaker's paragraphs, one per nonblank line, instead of JSON",
    )
    try:
        args = parser.parse_args()
        from .pipeline import draft

        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise Reject("size")
        view = _text_view(raw, args.text) if args.text is not None else parse(strict_json(raw))
        if args.rules and args.expected_sha256 is not None:
            raise Reject("incompatible_adapter")
        if args.adapter is not None:
            if not args.adapter.strip():
                raise Reject("incompatible_adapter")
            # Avoid even loading the base for an already ineligible request.
            from .rules import screen_view

            screen_view(view)
            # The CLI has a closed error protocol. Dependency diagnostics can
            # contain filesystem paths and must not enter the host's logs.
            with _quiet_dependencies():
                try:
                    from .model import load

                    response = draft(view, load(args.adapter, expected_sha256=args.expected_sha256))
                except Reject as exc:
                    response = {"status": "abstain", "reason": str(exc)}
                except (Exception, SystemExit):
                    response = {"status": "abstain", "reason": "unavailable"}
        else:
            response = draft(view)
    except Reject as exc:
        response = {"status": "abstain", "reason": str(exc)}
    except Exception:
        response = {"status": "abstain", "reason": "unavailable"}
    # The wire format is always UTF-8, including under an ASCII locale.
    # Unbuffered writes avoid a second, diagnostic flush on a broken pipe.
    try:
        data = memoryview((json.dumps(response, ensure_ascii=False) + "\n").encode())
        while data:
            n = os.write(sys.stdout.fileno(), data)
            if not n:
                return 2
            data = data[n:]
    except (OSError, UnicodeError, AttributeError, ValueError):
        return 2
    return 0 if response["status"] == "review" else 2


if __name__ == "__main__":
    raise SystemExit(main())
