import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import indexnow  # noqa: E402

A, B, C = (f"https://wayne.is-a.dev/{n}/" for n in "abc")


class IndexNowTest(unittest.TestCase):
    def test_only_new_changed_and_removed_addresses_are_sent(self):
        self.assertEqual(indexnow.changed({"pages": {A: "1", B: "1"}}, {"pages": {A: "1", B: "2", C: "1"}}), [B, C])
        self.assertEqual(indexnow.changed({"pages": {A: "1", B: "1"}}, {"pages": {A: "1"}}), [B])
        self.assertEqual(indexnow.changed({"commit": "x"}, {"pages": {A: "1"}}), [A])

    def test_the_message_names_the_key_file_of_the_site(self):
        got = indexnow.message([A])
        self.assertEqual(got["host"], "wayne.is-a.dev")
        self.assertTrue((indexnow.DOCS / f"{got['key']}.txt").is_file())
        self.assertEqual(got["keyLocation"], f"https://wayne.is-a.dev/{got['key']}.txt")

    def sent(self, before, after):
        with tempfile.TemporaryDirectory() as folder, mock.patch("urllib.request.urlopen") as send, \
                contextlib.redirect_stdout(io.StringIO()):
            old, new = Path(folder, "old"), Path(folder, "new")
            if before is not None:
                old.write_text(before)
            new.write_text(json.dumps(after))
            indexnow.main(old, new)
            return send.call_count

    def test_nothing_is_sent_without_a_change_or_without_the_old_build(self):
        self.assertEqual(self.sent(json.dumps({"pages": {A: "1"}}), {"pages": {A: "1"}}), 0)
        self.assertEqual(self.sent(None, {"pages": {A: "1"}}), 0)
        self.assertEqual(self.sent("", {"pages": {A: "1"}}), 0)
        self.assertEqual(self.sent(json.dumps({"pages": {A: "1"}}), {"pages": {A: "2"}}), 1)


if __name__ == "__main__":
    unittest.main()
