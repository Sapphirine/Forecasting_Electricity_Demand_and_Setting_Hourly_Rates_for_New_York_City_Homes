"""Archive integrity, local references and executed-worker receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from unittest.mock import patch
import json
import re
import shutil

import pandas as pd
from scripts.gcp_review.verify import published, verify_returned_tables
from src import spark_household_groups as grouping

from scripts.check_local_links import markdown_targets, resolve
from scripts.gcp_review import source_record
from scripts.check_release import scan, recheck
from scripts import validation_cloud
from scripts.release_manifest import (
    ROOT,
    add,
    check_text,
    entry,
    inventory,
    local_file,
    permitted,
    verify,
)


class PortablePackage(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="nyc-release-test-")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / "scripts").mkdir()
        self.source = self.root / "scripts" / "one.txt"
        self.source.write_text("guide.md\n")
        self.guide = self.root / "guide.md"
        self.guide.write_text('# Visible\n<a id="start"></a>\n')

    def test_inventory_is_explicit_and_paths_are_local(self):
        self.assertEqual(inventory("one", self.root), [Path("guide.md")])
        self.assertEqual(local_file("guide.md", self.root), self.guide)
        for path in [
            "",
            "/a",
            "a/../b",
            "a//b",
            "x/./a",
            "../guide.md",
            "x:a",
            "x\\a",
            "x/ y/.ssh",
            "._foo",
            ".git/config",
            "path/\0",
            "k.pem",
            "run.log",
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                permitted(path)
        self.source.write_text("guide.md\nGUIDE.md\n")
        with self.assertRaises(ValueError):
            inventory("one", self.root)
        (self.root / "linked").symlink_to(
            self.root / "scripts", target_is_directory=True
        )
        with self.assertRaises(FileNotFoundError):
            local_file("linked/one.txt", self.root)

    def test_archives_are_stable_and_detect_changed_bytes(self):
        expected = {"guide.md": self.guide}
        archives = []
        for index in range(2):
            path = self.root / f"release{index}.zip"
            with ZipFile(path, "w") as z:
                add(z, self.guide, "guide.md")
            archives.append(path.read_bytes())
            self.assertEqual(verify(path, expected), 1)
        self.assertEqual(*archives)
        with ZipFile(path, "w") as z:
            z.writestr(entry("guide.md"), b"lost")
        with self.assertRaisesRegex(ValueError, "Different archive bytes"):
            verify(path, expected)
        with ZipFile(path, "a") as z:
            z.writestr(entry("extra.csv"), b"ignored")
        with self.assertRaisesRegex(ValueError, "extra"):
            verify(path, expected)

    def test_changed_extracted_file_invalidates_run(self):
        baseline = scan(self.root, ["guide.md"])
        (self.root / "scratch.log").write_text("unpublished work")
        self.assertEqual(recheck(self.root, baseline), 1)
        self.guide.write_text("updated")
        with self.assertRaisesRegex(ValueError, "were modified"):
            recheck(self.root, baseline)

    def test_markdown_inline_nested_link_and_anchors(self):
        page = self.root / "Read (me).md"
        tokens = "[main](Read%20(me).md#visible) [again](#start)\n[detail]: <Read (me).md#visible>\n"
        page.write_text(self.guide.read_text() + tokens)
        links = list(markdown_targets(tokens))
        self.assertEqual(len(links), 3)
        for raw in links:
            self.assertEqual(resolve(raw, page, self.root), page)
        self.assertIsNone(resolve("https://example.org/", page, self.root))
        with self.assertRaisesRegex(ValueError, "Missing section"):
            resolve("#vissible", page, self.root)
        with self.assertRaises(FileNotFoundError):
            resolve("../", page, self.root)
        html = self.root / "demo.html"
        html.write_text('<h1 id="price">Details</h1>')
        self.assertEqual(resolve("demo.html#price", page, self.root), html)
        with self.assertRaisesRegex(ValueError, "Missing section"):
            resolve("demo.html#lost", page, self.root)

    def test_status_does_not_override_inconsistent_device_ledgers(self):
        for name in ["extras", "sensitivity"]:
            shutil.copytree(published / name, self.root / name)
        verify_returned_tables(self.root)
        ledger = self.root / "sensitivity/device_parity.csv"
        records = pd.read_csv(ledger)
        records.loc[1, "net_saving_usd_cpu"] += 5.0
        records.to_csv(ledger, index=False)
        with self.assertRaises((AssertionError, ValueError)):
            verify_returned_tables(self.root)
        with (self.root / "extras/bill_ceiling.csv").open("a") as target:
            print("extra,entry", file=target)
        with self.assertRaisesRegex(ValueError, "supplemental table"):
            verify_returned_tables(self.root)

    def test_detect_membership_swap_preserving_cluster_agreement(self):
        groups = pd.read_csv(
            grouping.OUT / "mllib_groups.csv", index_col="household_id"
        ).sort_index()
        group = groups.loc[groups.original_group == "Higher flex"].groupby(
            "mllib_group"
        )
        row1, row2 = group.head(1).index
        base = (groups.original_group == groups.mllib_group).sum()
        groups.loc[[row1, row2], "mllib_group"] = groups.loc[
            [row2, row1], "mllib_group"
        ].to_numpy()
        self.assertEqual((groups.original_group == groups.mllib_group).sum(), base)
        with self.assertRaisesRegex(ValueError, "MLlib assignment"):
            grouping.check(groups, published=True)

    def test_worker_base_ties_sources_and_inputs_to_tar_hash(self):
        import io
        import tarfile

        data = self.root / "data"
        data.mkdir()
        (data / "panel").write_bytes(b"kWh")
        with ZipFile(self.root / "base-source.zip", "w") as z:
            z.writestr("src/test.py", b"pass")
        rows = ["path,bytes,sha256"]
        example = io.BytesIO()
        with tarfile.open(fileobj=example, mode="w") as tar:
            for name, raw in [("src/test.py", b"pass"), ("data/panel", b"kWh")]:
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
                rows.append(f"{name},{len(raw)},{validation_cloud.digest(raw)}")
        path = self.root / "base-members.csv"
        path.write_text("\n".join(rows) + "\n")

        def rebuild():
            restored = io.BytesIO()
            n = validation_cloud.write_base(
                restored,
                root=self.root,
                folder=self.root,
                expected=validation_cloud.digest(example.getvalue()),
            )
            self.assertEqual(n, 2)
            self.assertEqual(restored.getvalue(), example.getvalue())

        rebuild()
        path.write_text("\n".join([rows[0], rows[2], rows[1]]) + "\n")
        with self.assertRaisesRegex(ValueError, "Different input tarball"):
            rebuild()
        (data / "panel").write_bytes(b"MWh")
        with self.assertRaisesRegex(ValueError, "Changed base file"):
            rebuild()
        with self.assertRaises(FileExistsError):
            validation_cloud.verify_base(self.guide)

    def test_private_identifiers_are_not_echoed(self):
        check_text(self.guide)
        secret = "billingAccounts/" + "-".join(["A1B2C3"] * 3)
        for material in [secret, "Bearer " + "x" * 50]:
            self.guide.write_text(material)
            with self.assertRaisesRegex(ValueError, "Private configuration") as error:
                check_text(self.guide)
            self.assertNotIn(material, str(error.exception))

    def test_billing_digest_and_project_check(self):
        from src import gcp_project as project
        from hashlib import sha256

        name = "billingAccounts/" + "test"
        info = dict(
            projectId=project.PROJECT, billingAccountName=name, billingEnabled=True
        )
        number = json.dumps({"projectNumber": project.PROJECT_NUMBER})
        pin = sha256(name.encode()).hexdigest()
        self.addCleanup(project.verify_project.cache_clear)
        with patch.object(project, "BILLING_SHA256", pin):
            for modified in [
                dict(billingAccountName=name + "X"),
                dict(billingEnabled=False),
                dict(projectId="other"),
            ]:
                project.verify_project.cache_clear()
                with patch.object(
                    project, "gcloud", return_value=json.dumps(info | modified)
                ) as api:
                    with self.assertRaisesRegex(RuntimeError, "failed verification"):
                        project.verify_project()
                    self.assertEqual(api.call_count, 1)
            with patch.object(
                project, "gcloud", side_effect=[json.dumps(info), number, "True"]
            ) as api:
                project.verify_project()
                self.assertEqual(api.call_count, 3)
        record = json.loads(
            Path("outputs/gpu_benchmark/gcp_cloud/run_receipt.json").read_text()
        )
        self.assertEqual(record["billing_sha256"], project.BILLING_SHA256)
        self.assertNotIn("billing", record)

    def test_gcp_receipt_sha256_and_offline_zip(self):
        source_record.check()
        record = json.loads(source_record.RECORD.read_text())
        self.assertTrue(re.fullmatch("[a-f0-9]{64}", record["archive_sha256"]))
        broken = self.root / "modified-worker.zip"
        broken.write_bytes(source_record.ARCHIVE.read_bytes() + b"\0")
        with (
            patch.object(source_record, "ARCHIVE", broken),
            self.assertRaisesRegex(ValueError, "source container has changed"),
        ):
            source_record.check()
        included = set(inventory("release-files"))
        for folder in ["data/raw/noaa", "paper-rebuild/analysis", "data/primary"]:
            self.assertTrue(any(p.is_relative_to(folder) for p in included))
        self.assertEqual(sum(p.is_relative_to("data/raw/noaa") for p in included), 4)
        self.assertEqual(
            sum(
                p.is_relative_to("data/primary") and p.suffix == ".parquet"
                for p in included
            ),
            100,
        )
        self.assertTrue(set(inventory("website-files")) <= included)

    def test_compact_archive_covers_code_and_site_without_recording(self):
        from scripts.package_source import CODE, GUIDE, inputs

        members = inputs()
        compact = set(members)
        full = {path.as_posix() for path in inventory("release-files")}
        self.assertLess(compact, full)
        self.assertTrue({path for path in full if Path(path).suffix in CODE} <= compact)
        self.assertTrue({p.as_posix() for p in inventory("website-files")} <= compact)
        self.assertFalse(any(f.endswith((".mp4", ".srt")) for f in compact))
        for raw in ("noaa", "nyiso", "operator", "resstock"):
            self.assertTrue(
                {file for file in full if file.startswith(f"data/raw/{raw}/")}
                <= compact
            )
        self.assertEqual(
            sum(
                str(p).startswith("data/primary/") and p.endswith(".parquet")
                for p in compact
            ),
            100,
        )
        for name in (GUIDE, "README.md", "docs/source-package.md"):
            page = members[name]
            for raw in markdown_targets(page.read_text(encoding="utf-8")):
                target = resolve(raw, page)
                if target is not None:
                    self.assertIn(target.relative_to(ROOT).as_posix(), compact)

    def test_compact_checksums_detect_guide_and_code_changes(self):
        from scripts import package_source as study

        guide = self.root / study.GUIDE
        guide.write_bytes(self.guide.read_bytes())
        code = self.root / "main.py"
        code.write_text("pass\n")
        files = {study.GUIDE: guide, "main.py": code}
        manifest = self.root / study.CHECKSUMS
        manifest.write_bytes(study.checksums(files))
        with patch.object(study, "inputs", return_value=files):
            study.check_directory(self.root)
            guide.write_text("Changed instructions\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.check_directory(self.root)
            guide.write_bytes(self.guide.read_bytes())
            code.write_text("raise RuntimeError\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.check_directory(self.root)

    def test_compare_companions_across_unpacked_editions(self):
        from scripts.check_release import companion_digests

        names = (
            "build/nyc-grid-website.zip",
            "deliverables/nyc-electricity-source.zip",
        )
        other = self.root / "other"
        for name in names:
            file = self.root / name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(b"original")
        optional = companion_digests(self.root, other)
        self.assertFalse(any(row["matched_local"] for row in optional.values()))
        for name in names:
            dest = other / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / name, dest)
        matches = companion_digests(self.root, other)
        self.assertTrue(all(row["matched_local"] for row in matches.values()))
        (other / names[1]).write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Stale"):
            companion_digests(self.root, other)

    def test_rebuild_verifies_members_and_enclosing_zip_separately(self):
        from scripts.check_release import verify_rebuild
        from scripts.release_manifest import digest

        destination = self.root / "deliverables/nyc-electricity-project.zip"
        destination.parent.mkdir()
        snapshot = scan(self.root, ["guide.md"])
        with ZipFile(destination, "w") as z:
            add(z, self.guide, "guide.md")
        reference = digest(destination)
        self.assertEqual(verify_rebuild(self.root, snapshot, reference), reference)
        with ZipFile(destination, "a") as z:
            z.comment = b"Independent metadata change"
        with self.assertRaisesRegex(ValueError, "ZIP bytes"):
            verify_rebuild(self.root, snapshot, reference)
        self.guide.write_text("Changed guide\n")
        with self.assertRaisesRegex(ValueError, "guide.md"):
            verify_rebuild(self.root, snapshot, reference)

    def test_solver_prefix_matches_executed_thermal_worker(self):
        worker = "e6893-nyc-cooling-1216152116.tar"
        with ZipFile(validation_cloud.ARCHIVE) as z:
            code = validation_cloud.contents(z.read(worker))
        validation_cloud.compare_controller(code)
        for key in ("src/citywide_bilevel.py", "src/thermal_bilevel.py"):
            altered = {**code, key: b"# replaced\n" + code[key]}
            with self.assertRaisesRegex(ValueError, "Controller differs"):
                validation_cloud.compare_controller(altered)
