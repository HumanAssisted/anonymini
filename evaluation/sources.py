"""Read pinned synthetic evaluation files only. No dataset loader scripts or model calls."""

import argparse
import ast
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from anonymini.schema import LANGUAGES

INDEX = Path(__file__).with_name("sources.json")
SOURCES = json.loads(INDEX.read_bytes())
LANGUAGE = {"English": "en", "Swedish": "sv", "Spanish": "es"}
NEMOTRON_PAIRS = 5000
MOZILLA_KEEP = {"ORG", "LOCATION", "PRODUCT", "DATE", "PUBLIC_NAME"}
MOZILLA_REPLACE = {
    "PERSON",
    "STREET_ADDRESS",
    "DOB",
    "ID_IN_CONTEXT",
    "SECRET_IN_CONTEXT",
    "USERNAME",
}

# Every replacement annotation counts for coverage, including types that do
# not have a unique local class. Only the crosswalk is used for typed recall.
CROSSWALK = {
    "PERSON": "person name first_name last_name givenname surname",
    "PLACE": "city state country gpe county coordinate local_latlng gps",
    "ORG": "company company_name organization",
    "JOB": "occupation",
    "ETHNICITY": "race_ethnicity",
    "AGE": "age",
    "DATE": "date date_of_birth date_time time dob",
    "CONTACT": (
        "phone phone_number telephonenum fax_number email email_address username user_name "
        "domain_name url ip ip_address ipv4 ipv6"
    ),
    "ADDRESS": "street_address address street buildingnum postcode zipcode zip_code",
    "ACCOUNT": (
        "account_number credit_card credit_card_number creditcardnumber credit_debit_card "
        "card iban iban_code bban bank_routing_number swift_bic swift_bic_code"
    ),
    "ID": (
        "id_in_context ssn us_ssn tax_id taxnum socialnum national_id idcardnum employee_id "
        "customer_id passport_number passportnum driver_license_number driverlicensenum "
        "us_driver_license certificate_license_number unique_id unique_identifier license_plate "
        "vehicle_identifier medical_record_number health_plan_beneficiary_number"
    ),
    # These finer groups remain visible even without a 1:1 BIO target.
    "SECRET": (
        "pin account_pin password api_key http_cookie cvv credit_card_security_code "
        "secret_in_context secret url_token"
    ),
    "DEVICE": "mac_address device_identifier",
    "ATTRIBUTE": (
        "nrp title gender sex biometric_identifier blood_type education_level employment_status "
        "language political_view religious_belief sexuality"
    ),
    "UNTYPED": "maskera",
}
KIND = {label: kind for kind, names in CROSSWALK.items() for label in names.split()}


# Upstream signals of risk, never policy ground truth. The actual screen
# sees only the input view, not these labels. Keep this slice separate from
# all-document coverage so an appropriate refusal is visible in the report.
RISK_LABELS = frozenset(
    "date_of_birth dob ssn us_ssn socialnum passport_number passportnum "
    "national_id idcardnum tax_id taxnum driver_license_number driverlicensenum us_driver_license "
    "medical_record_number health_plan_beneficiary_number".split()
)


@dataclass(frozen=True, order=True)
class Mark:
    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class Document:
    source: str
    language: str
    text: str
    group: str
    marks: tuple[Mark, ...]
    keep: tuple[Mark, ...] = ()
    ignore: tuple[Mark, ...] = ()
    risk_label: bool = False
    nested: int = 0


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def verify(path, source):
    with path.open("rb") as data:
        if (
            path.stat().st_size != source["bytes"]
            or hashlib.file_digest(data, "sha256").hexdigest() != source["sha256"]
        ):
            raise ValueError("incorrect dataset bytes")


def urls(name, source):
    repo = source["repo"]
    sha = source["revision"]
    path = source["path"]
    if name in {"maskera", "presidio"}:
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"
        return [f"{url}/{f}" for f in source["files"]] if name == "maskera" else [url]
    return [f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{path}"]


def fetch(root):
    """The only network operation. Download with no credentials, verify before use."""
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    for name, source in SOURCES.items():
        path = root / source["file"]
        if not path.exists():
            if shutil.disk_usage(root).free < 20 * 2**30 + source["bytes"]:
                raise SystemExit("disk budget")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                partial = Path(tmp) / "download"
                with partial.open("xb") as out:
                    for url in urls(name, source):
                        with urllib.request.urlopen(url, timeout=90) as stream:
                            while chunk := stream.read(512 * 1024):
                                if out.tell() + len(chunk) > source["bytes"]:
                                    raise ValueError("unexpected download size")
                                out.write(chunk)
                verify(partial, source)
                partial.replace(path)
        verify(path, source)


def maskera(text):
    # Restricted data literals only. Never import or execute the JavaScript.
    for section in text.split("export default ")[1:]:
        block = section.split("\n]")[0] + "]"
        literal = re.sub(
            r"^    (id|kategori|text|forvantad):", r'    "\1":', block, flags=re.MULTILINE
        )
        yield from ast.literal_eval(literal)


def parquet(path, columns=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    file = pq.ParquetFile(path)
    for part in file.iter_batches(batch_size=128, columns=columns, use_threads=False):
        yield from part.to_pylist()


def records(name, path):
    if name == "presidio":
        yield from json.loads(path.read_bytes())
    elif name == "maskera":
        yield from maskera(path.read_text(encoding="utf-8"))
    elif name == "openpii":
        with path.open(encoding="utf-8") as stream:
            yield from map(json.loads, stream)
    else:
        columns = {
            "finance": ["language", "generated_text", "pii_spans", "document_type"],
            "gretel": ["text", "entities", "document_type"],
            "mozilla": ["language", "origin", "text", "group_id", "spans"],
            "nemotron": ["uid", "locale", "text", "spans"],
        }
        yield from parquet(path, columns[name])


def read_labels(name, row, text):
    """Return original half-open offsets, an entity label, value if known and action."""
    if name == "presidio":
        for s in row["spans"]:
            yield (
                s["start_position"],
                s["end_position"],
                s["entity_type"],
                s["entity_value"],
                "mask",
            )
    elif name in {"gretel", "maskera"}:
        if name == "gretel":
            entities = ast.literal_eval(row["entities"])
            values = [(s["entity"], s["types"][0]) for s in entities if len(s["types"]) == 1]
            if len(values) != len(entities):
                raise ValueError("ambiguous Gretel type")
        else:
            values = [(s, "maskera") for s in row["forvantad"]]
        for value, label in values:
            if not value or value not in text or (name == "gretel" and text.count(value) != 1):
                raise ValueError("unlocatable annotation")
            pattern = re.escape(value)
            if name == "maskera":
                # Preserve a Swedish genitive s after a word, but don't count
                # a repeated name inside an unrelated compound.
                if re.match(r"\w", value[0]):
                    pattern = r"(?<!\w)" + pattern
                if re.match(r"\w", value[-1]):
                    pattern += r"(?=s\b|\b)" if value[-1].isalpha() else r"(?!\w)"
            matches = list(re.finditer(pattern, text))
            if not matches:
                raise ValueError("unlocatable annotation")
            for match in matches:
                yield *match.span(), label, value, "mask"
    elif name == "mozilla":
        for s in row["spans"]:
            label = s["label"]
            if label not in MOZILLA_REPLACE | MOZILLA_KEEP | {"IGNORE"}:
                raise ValueError("unknown Mozilla action")
            action = (
                "mask" if label in MOZILLA_REPLACE else "ignore" if label == "IGNORE" else "keep"
            )
            yield s["start"], s["end"], s["type"] or label, None, action
    elif name == "openpii":
        for s in row["privacy_mask"]:
            yield s["start"], s["end"], s["label"], s["value"], "mask"
    elif name == "finance":
        for s in json.loads(row["pii_spans"]):
            yield s["start"], s["end"], s["label"], None, "mask"
    elif name == "nemotron":
        for s in ast.literal_eval(row["spans"]):
            yield s["start"], s["end"], s["label"], str(s["text"]), "mask"
    else:
        raise ValueError("unknown dataset")


def document(name, row, language):
    field = {"presidio": "full_text", "openpii": "source_text", "finance": "generated_text"}
    text = row[field.get(name, "text")]
    buckets = {"mask": [], "keep": [], "ignore": []}
    # The Mozilla action can be more specific than the entity type, e.g.
    # DOB vs DATE. Do not lose either signal when deriving the risk slice.
    risk = name == "mozilla" and any(
        s["label"] in {"DOB", "SECRET_IN_CONTEXT"} for s in row["spans"]
    )
    for a, b, label, value, action in read_labels(name, row, text):
        if not (0 <= a < b <= len(text)) or (value is not None and value != text[a:b]):
            return None
        # Only surrounding whitespace can be excluded. Do not repair bad offsets.
        while a < b and text[a].isspace():
            a += 1
        while a < b and text[b - 1].isspace():
            b -= 1
        if a >= b:
            return None
        kind = KIND[label.lower()] if action == "mask" else action.upper()
        if action == "mask" and (kind == "SECRET" or label.lower() in RISK_LABELS):
            risk = True
        buckets[action].append(Mark(a, b, kind))

    marks = tuple(sorted(set(buckets["mask"])))
    nested = 0
    if name == "maskera":
        # With no types or offsets, one encompassing target is sufficient
        # to check a full name and a nested first name at the same position.
        maximal = tuple(
            m
            for m in marks
            if not any(q != m and q.start <= m.start and m.end <= q.end for q in marks)
        )
        nested = len(marks) - len(maximal)
        marks = maximal
    if name == "openpii":
        # Collapse the same masked wording across generated values.
        pattern = re.sub(r"\d+", "", row["masked_text"].casefold())
        group = fingerprint(" ".join(pattern.split()))
    else:
        key = {
            "presidio": "template_id",
            "gretel": "document_type",
            "finance": "document_type",
            "mozilla": "group_id",
            "maskera": "kategori",
            "nemotron": "uid",
        }[name]
        group = str(row[key])
    return Document(
        name,
        language,
        text,
        group,
        marks,
        tuple(sorted(set(buckets["keep"]))),
        tuple(sorted(set(buckets["ignore"]))),
        risk,
        nested,
    )


def selected_pairs(path):
    pairs = Counter()
    for row in parquet(path, ["uid", "locale"]):
        pairs[row["uid"], row["locale"]] += 1
    ids = {uid for uid, _ in pairs}
    if len(ids) != 50_000 or any(
        pairs[uid, variant] != 1 for uid in ids for variant in ("us", "intl")
    ):
        raise ValueError("Nemotron locale pairs changed")
    return set(sorted(ids, key=fingerprint)[:NEMOTRON_PAIRS])


def documents(root, audit):
    seen = {}
    for name, source in SOURCES.items():
        path = root / source["file"]
        verify(path, source)
        stats = audit[name] = Counter()
        selected = selected_pairs(path) if name == "nemotron" else None
        for row in records(name, path):
            stats["rows"] += 1
            language = row.get("language", "sv" if name == "maskera" else "en")
            language = LANGUAGE.get(language, language)
            if language not in LANGUAGES or row.get("origin", "synthetic") != "synthetic":
                stats["out_of_scope"] += 1
                continue
            if selected is not None and row["uid"] not in selected:
                stats["not_sampled"] += 1
                continue
            doc = document(name, row, language)
            if doc is None:
                stats["invalid_annotation"] += 1
                continue
            key = fingerprint(doc.text)
            labels = (language, doc.marks, doc.keep, doc.ignore, doc.risk_label)
            if key in seen:
                if seen[key] != labels:
                    raise ValueError("conflicting annotations for duplicate text")
                stats["duplicate"] += 1
                continue
            seen[key] = labels
            stats["selected"] += 1
            stats["targets"] += len(doc.marks)
            stats["nested_removed"] += doc.nested
            stats["risk_label"] += int(doc.risk_label)
            stats["with_overlaps"] += int(
                any(x.end > y.start for x, y in zip(doc.marks, doc.marks[1:], strict=False))
            )
            stats["multiline"] += int("\n" in doc.text or "\r" in doc.text)
            yield doc
        if stats["rows"] != source["rows"]:
            raise ValueError("unexpected dataset length")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.data)
    audit = {}
    groups = Counter(f"{d.source}/{d.language}" for d in documents(args.data, audit))
    print(json.dumps({"selection": audit, "languages": groups}, indent=2, sort_keys=True))
