"""Build or verify the portable EECS 6893 release without walking the working tree."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__:
    from .release_manifest import (
        ROOT,
        add,
        check_text,
        digest,
        inventory,
        local_file,
        verify,
    )
else:
    from release_manifest import (
        ROOT,
        add,
        check_text,
        digest,
        inventory,
        local_file,
        verify,
    )

DIRECTORY = "nyc-electricity-project"
TARGET = ROOT / "deliverables" / (DIRECTORY + ".zip")
CHECKSUMS = Path("deliverables/project-sha256.txt")
INTRODUCTION_SHA256 = "a2a1afe4267c466c65067e29074d82a7c20cbef57e0d64afee91c9ab38e44a08"


def files():
    """The only release members, in deterministic order."""
    for rel in inventory("release-files"):
        if ROOT / rel == TARGET or rel == CHECKSUMS:
            raise ValueError(f"Self-reference in the project inventory: {rel}")
        yield local_file(rel)
    yield local_file(CHECKSUMS)


def content_manifest():
    entries = inventory("release-files")
    required = {
        "Makefile",
        "scripts/release-files.txt",
        "scripts/source-files.txt",
        "scripts/package_source.py",
        "docs/source-package.md",
        "scripts/website-files.txt",
        "scripts/lab-tables.txt",
        "scripts/package_project.py",
        "scripts/release_manifest.py",
        "requirements/validation.txt",
        "README.md",
        "docs/submission.md",
        "data/raw/noaa/2018-72503014732.csv",
        "data/raw/noaa/2019-72503014732.csv",
        "outputs/gcp_review/executed-source.zip",
        "outputs/validation/cloud/workers.zip",
        "outputs/validation/cloud/base-members.csv",
        "outputs/validation/cloud/base-source.zip",
        "outputs/validation/spark/annual-columns.csv",
        "requirements/annual-storage-linux-64.yml",
        "requirements/linux-cpu-constraints.txt",
        "scripts/check_release.py",
        "paper-rebuild/analysis/verify.py",
        "paper-rebuild/SHA256SUMS",
        "presentation/speaker-notes.md",
        "deliverables/report.pdf",
        "deliverables/slides.pptx",
        "deliverables/slides.pdf",
        "deliverables/introduction.mp4",
        "deliverables/project-information.txt",
        "report/report.tex",
        "report/validation.tex",
    }
    allowed = set(entries)
    missing = (
        {Path(p) for p in required}
        | set(inventory("website-files"))
        | set(inventory("lab-tables"))
        | set(inventory("source-files"))
    ) - allowed
    if missing:
        raise ValueError(f"Release lacks dependencies: {sorted(missing)}")
    if TARGET.relative_to(ROOT) in allowed or CHECKSUMS in allowed:
        raise ValueError(
            "Do not include generated checksums or the project ZIP in its own manifest"
        )
    if digest(local_file("deliverables/introduction.mp4")) != INTRODUCTION_SHA256:
        raise ValueError("The introduction differs from the pinned release")
    if (ROOT / CHECKSUMS).is_symlink() or TARGET.is_symlink():
        raise ValueError("Refusing to overwrite an output link")
    for name in entries:
        check_text(local_file(name))
    return "".join(
        f"{digest(local_file(name))}  {name.as_posix()}\n" for name in entries
    )


def verify_contents():
    if local_file(CHECKSUMS).read_text(encoding="utf-8") != content_manifest():
        raise ValueError("Local release differs from its SHA-256 manifest")
    print("Matched the complete project inventory to its SHA-256 manifest.")


def assemble(path, inputs):
    if path.is_symlink() or path.resolve() in {p.resolve() for p in inputs.values()}:
        raise ValueError("The archive and its inputs require distinct, regular paths")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "release.zip"
        with ZipFile(temporary, "w") as out:
            for name, original in inputs.items():
                add(out, original, name)
        count = verify(temporary, inputs)
        temporary.replace(path)
    print(
        f"Verified {count} files in {path.name} ({path.stat().st_size / 2**20:.1f} MiB)."
    )


def write_submission(path):
    """Optional wrapper with hand-in documents and the complete nested project."""
    names = (
        "report.pdf",
        "slides.pdf",
        "slides.pptx",
        "project-information.txt",
        TARGET.name,
    )
    if path.suffix != ".zip" or path.resolve() in set(files()):
        raise ValueError("Choose a separate ZIP outside the release inventory")
    assemble(path, {name: TARGET.parent / name for name in names})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-archive", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Verify extracted files without rebuilding"
    )
    args = parser.parse_args()
    if args.check:
        if args.submission_archive:
            parser.error("The --check mode does not write an archive")
        verify_contents()
        return
    manifest = content_manifest()
    (ROOT / CHECKSUMS).write_text(manifest, encoding="utf-8")
    inputs = {
        DIRECTORY + "/" + path.relative_to(ROOT).as_posix(): path for path in files()
    }
    assemble(TARGET, inputs)
    verify_contents()
    if args.submission_archive:
        write_submission(args.submission_archive)


if __name__ == "__main__":
    main()
