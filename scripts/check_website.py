"""Test the verified, extracted website with only the packaged browser assets."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__:
    from .check_local_links import site_links
    from .package_site import ROOT, TARGET, INDEX, dependencies
    from .release_manifest import verify
else:
    from check_local_links import site_links
    from package_site import ROOT, TARGET, INDEX, dependencies
    from release_manifest import verify


def check(archive, browser):
    files = dependencies()
    with TemporaryDirectory(prefix="nyc-grid-site-") as directory:
        unpacked = Path(directory).resolve()
        with archive.open("rb") as stream:
            count = verify(stream, files, {"index.html": INDEX})
            stream.seek(0)
            with ZipFile(stream) as z:
                z.extractall(unpacked)
        links = site_links(unpacked)
        print(f"Matched all {count} website members and {links} static links.", flush=True)
        site = unpacked / "dashboard"
        demo = site / "demo.html"
        controls = ["--page", demo]
        for name, options in (
            ("site", ["--site", site]),
            ("market_history", controls),
            ("dashboard", controls),
            ("lab", ["--site", site, "--url", demo.as_uri()]),
            ("pricing", controls),
        ):
            cmd = [sys.executable, ROOT / "scripts" / f"check_{name}.py", *options]
            if browser:
                cmd += ["--browser", browser]
            subprocess.run(cmd, cwd=unpacked, check=True, timeout=180)
    print("All five browser checks used the standalone website ZIP.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=TARGET)
    parser.add_argument("--browser")
    args = parser.parse_args()
    check(args.archive, args.browser)
