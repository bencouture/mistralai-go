import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("releases", Path(__file__).with_name("mistral-releases.py"))
releases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(releases)


class ReleaseLinksTest(unittest.TestCase):
    def test_only_release_note_paths_are_collected(self):
        parser = releases.Links()
        parser.feed('''<a href="/resources/release-notes/new-model">one</a>
                       <a href="/resources/release-notes/new-model">duplicate</a>
                       <a href="https://evil.example/resources/release-notes/fake">bad</a>
                       <a href="/resources/release-notes/../other">bad</a>
                       <a href="/resources/release-notes">index</a>''')
        self.assertEqual(parser.paths, {"/resources/release-notes/new-model"})

    def test_new_notes_are_recorded_without_forgetting_removed_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            baseline = temp / "baseline"
            baseline.write_text("/resources/release-notes/old\n")
            output = temp / "output"
            pages = {
                releases.INDEX: '<a href="/resources/release-notes/new">new</a>',
                '/resources/release-notes/new.md': '# New model\nDetails',
            }
            with patch.object(releases, "BASELINE", baseline), \
                 patch.object(releases, "fetch", side_effect=pages.__getitem__), \
                 patch.dict(os.environ, {"RUNNER_TEMP": directory, "GITHUB_OUTPUT": str(output)}), \
                 patch.object(releases.sys, "argv", ["monitor"]):
                releases.main()
            self.assertEqual(set((temp / "mistral-baseline.txt").read_text().splitlines()),
                             {"/resources/release-notes/old", "/resources/release-notes/new"})
            self.assertIn("# New model", (temp / "mistral-notes.md").read_text())
            self.assertEqual(output.read_text(), "new=true\n")


if __name__ == "__main__":
    unittest.main()
