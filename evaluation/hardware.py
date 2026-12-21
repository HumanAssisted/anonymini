"""Bind local comparisons to one Unicode policy and a non-identifying CPU class."""

import hashlib
import json
import platform
import subprocess
import sys
import unicodedata
from pathlib import Path


def python_version():
    """The admission tables and reference normalization use Unicode 14."""
    if sys.version_info[:2] != (3, 11) or unicodedata.unidata_version != "14.0.0":
        raise ValueError("evaluation requires Python 3.11 with Unicode 14.0.0")
    return list(sys.version_info[:3])


def hardware():
    """Bind trial comparisons to the same platform without exporting host IDs."""
    machine = platform.machine()
    if machine not in ("arm64", "aarch64", "x86_64"):
        raise ValueError("unsupported comparison CPU")
    try:
        if sys.platform == "darwin":
            brand = (
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], timeout=5
                )
                .decode()
                .strip()
            )
        elif sys.platform == "linux":
            parts = set()
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                name, _, value = line.partition(":")
                if name.strip() in {"model name", "CPU part", "CPU implementer"} and value.strip():
                    parts.add((name.strip(), value.strip()))
            brand = sorted(parts)
        else:
            raise ValueError("unsupported comparison host")
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise ValueError("cannot read CPU description") from None
    if not brand:
        raise ValueError("missing CPU description")
    raw = json.dumps(brand, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "system": sys.platform,
        "machine": machine,
        "cpu_sha256": hashlib.sha256(raw).hexdigest(),
    }
