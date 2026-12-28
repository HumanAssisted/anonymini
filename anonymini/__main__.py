"""A single bounded view on stdin. No raw text in errors or logs."""

import argparse
import ctypes
import json
import os
import sys
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout, suppress

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None

from .schema import LANGUAGES, MAX_BYTES, MAX_TURNS, Reject, View, parse, strict_json


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error includes untrusted raw tokens and paths.
        raise Reject("arguments")


class _Once(argparse.Action):
    """Never allow a later value to override the first."""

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


def _flush_c_stdio():
    with suppress(OSError, AttributeError, ValueError):
        libc = ctypes.CDLL(None)
        libc.fflush.argtypes = [ctypes.c_void_p]
        libc.fflush.restype = ctypes.c_int
        libc.fflush(None)


@contextmanager
def _quiet_stream(fd, original, system, redirect):
    """Single-process CLI only. Native code can write directly to the descriptor."""

    def flush_original():
        for stream in (original, system):
            if stream is not None:
                with suppress(OSError, ValueError):
                    stream.flush()
        _flush_c_stdio()

    flush_original()
    try:
        previous = os.dup(fd)
    except OSError:
        previous = None
    inherited = os.get_inheritable(fd) if previous is not None else False
    try:
        with open(os.devnull, "w", encoding="utf-8", errors="ignore") as sink:
            sink_fd = sink.fileno()
            # Helpers inheriting the descriptor must get /dev/null, never a closed
            # descriptor that a later open could silently reuse.
            if sink_fd != fd:
                os.dup2(sink_fd, fd, inheritable=True)
            else:
                os.set_inheritable(fd, True)
            try:
                with redirect(sink):
                    yield
            finally:
                try:
                    flush_original()
                finally:
                    if previous is not None:
                        os.dup2(previous, fd, inheritable=inherited)
                    elif sink_fd != fd:
                        with suppress(OSError):
                            os.close(fd)
    finally:
        if previous is not None:
            os.close(previous)


@contextmanager
def _quiet_dependencies(*, stdout=False):
    # Research verification can emit checked examples during its model session.
    with ExitStack() as stack:
        stack.enter_context(_quiet_stream(2, sys.stderr, sys.__stderr__, redirect_stderr))
        if stdout:
            stack.enter_context(_quiet_stream(1, sys.stdout, sys.__stdout__, redirect_stdout))
        yield


def _dup_response_fd(fd: int) -> int:
    """Duplicate fd onto a non-inheritable descriptor above standard stdio (0, 1, 2)."""
    if fcntl is not None and hasattr(fcntl, "F_DUPFD_CLOEXEC"):
        return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    extras = []
    try:
        while True:
            copied = os.dup(fd)
            if copied >= 3:
                os.set_inheritable(copied, False)
                return copied
            extras.append(copied)
    finally:
        for extra in extras:
            with suppress(OSError):
                os.close(extra)


def _redirect_stdio_to_devnull(*, keep_stderr_quiet=False):
    """Redirect fd 1 (and optionally fd 2) to /dev/null through process exit."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        if devnull != 1:
            os.dup2(devnull, 1, inheritable=True)
        else:
            os.set_inheritable(1, True)
        if keep_stderr_quiet:
            if devnull != 2:
                os.dup2(devnull, 2, inheritable=True)
            else:
                os.set_inheritable(2, True)
    finally:
        if devnull != 1 and (not keep_stderr_quiet or devnull != 2):
            os.close(devnull)
    for stream in (sys.stdout, sys.__stdout__):
        if stream is not None:
            with suppress(AttributeError, OSError, ValueError):
                stream.reconfigure(encoding="utf-8", errors="ignore")
    if keep_stderr_quiet:
        for stream in (sys.stderr, sys.__stderr__):
            if stream is not None:
                with suppress(AttributeError, OSError, ValueError):
                    stream.reconfigure(encoding="utf-8", errors="ignore")


def _flush_all_stdio():
    for stream in (sys.stdout, sys.__stdout__, sys.stderr, sys.__stderr__):
        if stream is not None:
            with suppress(OSError, ValueError):
                stream.flush()
    _flush_c_stdio()


def main(*, _keep_stderr_quiet=False) -> int:
    parser = _Parser(prog="anonymini", allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--rules", action="store_true", help="use deterministic rules only")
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
    parser.add_argument(
        "--output-mode",
        action=_Once,
        choices=("replace", "annotate"),
        help="replace (default) or annotate with original sensitive text for local review only",
    )
    response_fd = None
    try:
        args = parser.parse_args()
        output_mode = args.output_mode or "replace"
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
            # The CLI has a closed error protocol. Save a response descriptor above
            # stdio first so even a partial redirection failure still reports JSON,
            # and keep stdio isolated through process shutdown so buffered native
            # output cannot flush after the JSON response.
            _flush_all_stdio()
            response_fd = _dup_response_fd(sys.stdout.fileno())
            _redirect_stdio_to_devnull(keep_stderr_quiet=_keep_stderr_quiet)
            with ExitStack() as stack:
                if not _keep_stderr_quiet:
                    stack.enter_context(_quiet_dependencies())
                try:
                    from .model import load

                    detector = load(args.adapter, expected_sha256=args.expected_sha256)
                    response = draft(view, detector, output_mode=output_mode)
                except Reject as exc:
                    response = {"status": "abstain", "reason": str(exc)}
                except (Exception, SystemExit):
                    response = {"status": "abstain", "reason": "unavailable"}
        else:
            response = draft(view, output_mode=output_mode)
    except Reject as exc:
        response = {"status": "abstain", "reason": str(exc)}
    except Exception:
        response = {"status": "abstain", "reason": "unavailable"}
    # The wire format is always UTF-8, including under an ASCII locale.
    # Unbuffered writes avoid a second, diagnostic flush on a broken pipe.
    try:
        target_fd = response_fd if response_fd is not None else sys.stdout.fileno()
        if response_fd is not None:
            for stream in (sys.stdout, sys.__stdout__):
                if stream is not None:
                    with suppress(OSError, ValueError):
                        stream.flush()
            _flush_c_stdio()
        data = memoryview((json.dumps(response, ensure_ascii=False) + "\n").encode())
        while data:
            n = os.write(target_fd, data)
            if not n:
                return 2
            data = data[n:]
    except (OSError, UnicodeError, AttributeError, ValueError):
        return 2
    finally:
        if response_fd is not None:
            with suppress(OSError):
                os.close(response_fd)
    return 0 if response["status"] in ("review", "annotated") else 2


def cli() -> int:
    """Standalone CLI entry point keeping stdout and stderr isolated through exit."""
    return main(_keep_stderr_quiet=True)


if __name__ == "__main__":
    raise SystemExit(cli())
