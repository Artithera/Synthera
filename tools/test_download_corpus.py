"""Offline regression tests for split-safe dataset preparation."""
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import download_corpus as dc


class DownloadTests(unittest.TestCase):
    def test_stream_cap_and_atomic_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "train" / "sample.txt"
            dc.copy_stream(io.BytesIO(b"abcdefghijklmnopqrstuvwxyz"), dest, 10)
            self.assertEqual(dest.read_bytes(), b"abcdefghij")
            self.assertFalse(dest.with_name("sample.txt.part").exists())

    def test_wiki_split_isolation_and_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "fixture.zip"
            files = {
                "wikitext-2-raw/wiki.train.raw": b"train bytes only",
                "wikitext-2-raw/wiki.valid.raw": b"validation bytes only",
                "wikitext-2-raw/wiki.test.raw": b"test bytes only",
            }
            with zipfile.ZipFile(archive, "w") as out:
                for name, data in files.items():
                    out.writestr(name, data)
            content = archive.read_bytes()
            spec = dict(dc.WIKI["wikitext2"])
            spec["size"] = len(content)
            spec["sha256"] = hashlib.sha256(content).hexdigest()
            manifest = {"schema": 1, "files": {}}

            def mocked_download(url, dest, **kwargs):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
                return dest

            with patch.dict(dc.WIKI, {"wikitext2": spec}), patch.object(dc, "download", mocked_download):
                dc.wikitext("wikitext2", root, manifest, 5, force=False, keep_cache=False)
            self.assertEqual((root / "train" / "wikitext2.txt").read_bytes(), b"train")
            self.assertEqual((root / "validation" / "wikitext2.txt").read_bytes(), b"validation bytes only")
            self.assertEqual((root / "test" / "wikitext2.txt").read_bytes(), b"test bytes only")
            self.assertEqual(len(manifest["files"]), 3)
            self.assertFalse((root / ".cache" / "wikitext-2-raw-v1.zip").exists())
            self.assertTrue(dc.usable(root / "train" / "wikitext2.txt", manifest,
                "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip",
                5, root, False))
            (root / "train" / "wikitext2.txt").write_bytes(b"wrong")
            self.assertFalse(dc.usable(root / "train" / "wikitext2.txt", manifest,
                "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip",
                5, root, False))

    def test_invalid_cap(self):
        with self.assertRaises(SystemExit) as error:
            dc.main(["--max-train-mib", "0"])
        self.assertEqual(error.exception.code, 2)

    def test_local_transfer_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.bin"
            source.write_bytes(b"reliable bytes of text")
            target = root / "downloaded.bin"
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            dc.download(source.as_uri(), target, sha256=sha, size=source.stat().st_size)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            with self.assertRaises(RuntimeError):
                dc.download(source.as_uri(), root / "incorrect.bin", sha256="0" * 64,
                            size=source.stat().st_size, retries=1)


if __name__ == "__main__":
    unittest.main()
