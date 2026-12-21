"""One local, low-priority CPU experiment per checkout. No daemon or scheduler."""

import fcntl
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# Same floor as the original single-size trainer. For already-cached bases
# only. Download and build capacity is a separate preflight.
MIN_RESERVE_GIB = 12
LOWEST = 20 if sys.platform == "darwin" else 19
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


class MemoryPressure(SystemExit):
    """Temporary pressure distinct from disk, RSS or monitoring failures."""


_initial_swapouts = None


def monitoring():
    """Always check Linux swap. On a Mac the opt-in also permits a stable warning."""
    return sys.platform == "linux" or (
        sys.platform == "darwin" and os.getenv("ANONYMINI_MONITOR_SWAP") == "1"
    )


def _vm_stats():
    stats = subprocess.check_output(["/usr/bin/vm_stat"], timeout=5)
    # A translated Python process may see a different page size.
    header = re.match(rb"Mach Virtual Memory Statistics: *\(page size of (\d+) bytes\)", stats)
    if not header or int(header[1]) not in (4096, 16384):
        raise SystemExit("Cannot verify virtual memory page size.")
    page_size = int(header[1])

    def counter(name):
        value = re.search(rb"^" + name + rb":\s+(\d+)\.", stats, re.MULTILINE)
        if not value:
            raise SystemExit("Cannot verify virtual memory counters.")
        return int(value[1])

    cache = min(counter(b"File-backed pages"), counter(b"Pages inactive"))
    return counter(b"Swapouts"), cache * page_size


def _counter(data, name, suffix=""):
    value = re.search(rf"^{name}\s+([0-9]+){suffix}$", data, re.MULTILINE)
    if not value:
        raise ValueError("missing memory counter")
    return int(value[1])


def _check_stalls(pressure):
    if not pressure.exists():
        return
    data = pressure.read_text()
    for name, limit in (("some", 10), ("full", 1)):
        value = re.search(rf"^{name} avg10=([0-9]+(?:\.[0-9]+)?) ", data, re.MULTILINE)
        if not value:
            raise ValueError("missing stall counter")
        if float(value[1]) >= limit:
            raise MemoryPressure("Sustained memory stalls.")


def _groups(proc, root):
    """Check visible v2 limits at the node and its enclosing slices."""
    membership = proc / "self/cgroup"
    if membership.exists() and root.is_dir():
        paths = [s[3:] for s in membership.read_text().splitlines() if s.startswith("0::")]
        if paths:
            if len(paths) != 1 or not paths[0].startswith("/") or ".." in Path(paths[0]).parts:
                raise ValueError("invalid cgroup membership")
            group = root / paths[0].lstrip("/")
            if not group.is_dir():
                raise ValueError("unavailable cgroup")
            while group != root:
                yield group
                group = group.parent
    yield root


def _linux_stats(proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
    """Read kernel counters without logging host paths or unrelated workloads."""
    available = _counter((proc / "meminfo").read_text(), "MemAvailable:", " kB") * 1024
    writes = _counter((proc / "vmstat").read_text(), "pswpout")
    if available < 512 * 2**20:
        raise MemoryPressure("Low available memory.")
    # PSI and the cgroup v2 root are optional. When exposed by the host,
    # avoid sustained stalls even before the first new write to swap.
    _check_stalls(proc / "pressure/memory")
    for group in _groups(proc, cgroup):
        _check_stalls(group / "memory.pressure")
        maximum = group / "memory.max"
        if maximum.exists() and (cap := maximum.read_text().strip()) != "max":
            used = int((group / "memory.current").read_text())
            reclaimable = _counter((group / "memory.stat").read_text(), "inactive_file")
            if min(int(cap), int(cap) - used + reclaimable) < 128 * 2**20:
                raise MemoryPressure("Low container memory.")
    return writes


def check_pressure():
    global _initial_swapouts
    if sys.platform == "linux":
        try:
            writes = _linux_stats()
        except (OSError, ValueError):
            raise SystemExit("Cannot verify memory pressure.") from None
        if _initial_swapouts is None:
            _initial_swapouts = writes
        elif writes != _initial_swapouts:
            raise MemoryPressure("Swap activity detected.")
        return
    if sys.platform != "darwin":
        return
    try:
        pressure = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=5
        ).strip()
        if pressure not in (b"1", b"2", b"4"):
            raise SystemExit("Cannot verify memory pressure.")
        if pressure == b"4" or pressure == b"2" and not monitoring():
            raise MemoryPressure("Memory pressure elevated.")
        if monitoring():
            if _initial_swapouts is None:
                _initial_swapouts, _ = _vm_stats()
                time.sleep(3)
            count, cache = _vm_stats()
            if count != _initial_swapouts or pressure == b"2" and cache < 12 * 2**30:
                raise MemoryPressure("Swap activity or memory reserve reached.")
    except (OSError, subprocess.SubprocessError):
        raise SystemExit("Cannot verify memory pressure.") from None


@contextmanager
def single_job():
    """Advisory lock shared by fits, scale experiments and native benchmarks."""
    if any(os.environ.get(name) != "1" for name in THREADS):
        raise SystemExit("Set the BLAS and OpenMP thread limits in the README before launch.")
    # nice -n increments the inherited priority. Normalize before hashing
    # run inputs so a resume from a different shell gets the same limit.
    try:
        if os.getpriority(os.PRIO_PROCESS, 0) < LOWEST:
            os.setpriority(os.PRIO_PROCESS, 0, LOWEST)
        if os.getpriority(os.PRIO_PROCESS, 0) != LOWEST:
            raise SystemExit("Cannot verify low scheduling priority.")
    except OSError:
        raise SystemExit("Cannot verify low scheduling priority.") from None
    with Path(__file__).open("rb") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An Anonymini experiment is already running.") from None
        global _initial_swapouts
        _initial_swapouts = None
        try:
            yield
        finally:
            _initial_swapouts = None


def disk_reserve(default=None):
    """A bounded explicit reserve for machines with an existing model cache."""
    value = os.getenv("ANONYMINI_RESERVE_GIB")
    if value is None:
        return default
    if not re.fullmatch(r"[1-9][0-9]{1,3}", value) or int(value) < MIN_RESERVE_GIB:
        raise SystemExit(f"Choose at least {MIN_RESERVE_GIB} GiB of free disk reserve.")
    return int(value)


def runtime_limits():
    return {
        "threads": {name: os.environ.get(name) for name in THREADS},
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "device": "cpu",
        "monitor_swap": monitoring(),
        "reserve_override_gib": disk_reserve(),
    }
