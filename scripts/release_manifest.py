"""Checked inventories and byte-stable ZIP output shared by local release commands."""

import hashlib
import re
from pathlib import Path
import shutil
import stat
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
STAMP = (2026, 12, 16, 0, 0, 0)
DOTFILES = {".gitignore", ".gitattributes"}


def permitted(relative):
    name = str(relative)
    path = Path(name)
    if (
        not name
        or path.is_absolute()
        or not path.parts
        or name != path.as_posix()
        or ":" in name
        or "\\" in name
        or any(not s.isprintable() or s != s.strip() for s in path.parts)
        or any(s in ("..", "__pycache__") or s.startswith(".") for s in path.parts)
        and name.removeprefix("nyc-electricity-project/") not in DOTFILES
        or path.suffix.lower() in {".log", ".tmp", ".pyc", ".aux", ".pem", ".key"}
    ):
        raise ValueError(f"Invalid release path {name!r}")
    return path


def inventory(name, root=ROOT):
    source = root / "scripts" / (name + ".txt")
    if source.is_symlink():
        raise ValueError(f"Unexpected inventory link {source}")
    entries = [
        permitted(line) for line in source.read_text(encoding="utf-8").splitlines()
    ]
    if not entries or len(set(str(x).casefold() for x in entries)) != len(entries):
        raise ValueError(f"Empty, duplicate or case-ambiguous inventory in {name}")
    return entries


def local_file(relative, root=ROOT):
    approved = root / permitted(relative)
    if approved.resolve() != approved or not approved.is_file():
        raise FileNotFoundError(f"Missing file or symlink in release: {relative}")
    return approved


# Keep login material and the billing identifier out of course deliverables.
# Report only the name of a flagged member, never its contents.
TEXT = {
    ".csv",
    ".html",
    ".ipynb",
    ".js",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".snapshot",
    ".tex",
    ".txt",
    ".yml",
}
PRIVATE = re.compile(
    rb"billingAccounts/[A-Z0-9]{6}-[A-Z0-9]{6}-[A-Z0-9]{6}"
    rb"|accounts\.google\.com/(?:o/|v3/signin)"
    rb"|ya29\.[\w-]{20,}|BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"
    rb"|Bearer [\w.-]{28,}|AIzaSy[\w-]{32,}"
    rb"|/home/[^/\s]+/\.config/gcloud/"
)


def check_text(path):
    if path.suffix.lower() in TEXT and PRIVATE.search(path.read_bytes()):
        raise ValueError(f"Private configuration or sign-in data in {path.name}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entry(name):
    rec = ZipInfo(permitted(name).as_posix(), STAMP)
    rec.create_system = 3
    mode = 0o755 if str(name).endswith(".sh") else 0o644
    rec.external_attr = (stat.S_IFREG | mode) << 16
    rec.compress_type = (
        ZIP_STORED if Path(name).suffix in {".zip", ".gz", ".mp4"} else ZIP_DEFLATED
    )
    return rec


def add(out, path, name):
    with path.open("rb") as src, out.open(entry(name), "w") as dest:
        shutil.copyfileobj(src, dest, 1024 * 1024)


def verify(path, expected, extra=None):
    """Check paths and *decompressed* bytes before replacing a prior artifact."""
    extra = extra or {}
    names = set(expected) | set(extra)
    with ZipFile(path) as z:
        if len(z.infolist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Missing, extra or duplicate ZIP member")
        for item in z.infolist():
            member = item.filename
            rec = entry(member)
            if (
                item.date_time != rec.date_time
                or item.external_attr != rec.external_attr
            ):
                raise ValueError(f"Unexpected metadata in {member}")
            if member in extra:
                if z.read(member) != extra[member]:
                    raise ValueError(f"Different generated file {member}")
                continue
            with z.open(item) as packed:
                actual = hashlib.file_digest(packed, "sha256").hexdigest()
            if actual != digest(expected[member]):
                raise ValueError(f"Different archive bytes in {member}")
    return len(names)
