"""Research history navigation integrity; scientific disposition remains human-reviewed."""
import json
import re
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "research/history"
RESULTS = ROOT / "experiments/results"
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
def attempt_rows():
    rows = re.findall(r"^\| (T\d{4}) \| (\d{3}) \|", (RESULTS / "INDEX.md").read_text(encoding="utf-8"), re.M)
    return rows
class HistoryTest(unittest.TestCase):
    def test_attempt_coverage(self):
        rows = attempt_rows()
        self.assertEqual(len(rows), len(set(rows)))
        actual = {(p.parent.parent.name, p.parent.name.removeprefix("attempt-"))
                  for p in RESULTS.glob("T*/attempt-*/result.json")}
        self.assertEqual(set(rows), actual)
        baseline = read(H / "attempts-baseline.json")["attempts"]
        keys = [(r["task"], r["attempt"]) for r in baseline]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(set(keys) <= actual)
        self.assertGreaterEqual(len(keys), 46)
        for task, attempt in keys:
            folder = RESULTS / task / ("attempt-" + attempt)
            for name in ("summary.md", "result.json", "execution.log", "metrics.jsonl", "environment.json"):
                self.assertTrue((folder / name).is_file(), str(folder / name))
    def test_cycle_index(self):
        rows = re.findall(r"^\| (C\d{4,}) \| \d{4}-\d{2}-\d{2} \|[^\n]*?\]\((cycles/\d{4}/C\d{4,}\.md)\)", (H / "INDEX.md").read_text(encoding="utf-8"), re.M)
        self.assertTrue(rows)
        self.assertEqual(len(rows), len({x[0] for x in rows}))
        self.assertEqual({p for _, p in rows}, {p.relative_to(H).as_posix() for p in (H / "cycles").glob("*/C*.md")})
        for ident, path in rows:
            self.assertEqual(Path(path).stem, ident)
            self.assertIn(ident, (H / path).read_text(encoding="utf-8"))
    def test_docs_register(self):
        reg = read(H / "docs-register.json")
        paths = [r["path"] for r in reg["surfaces"]]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertTrue({"README.md", "README.pl.md", "PROJECT_STATE.md", "ROADMAP.md", "CHANGELOG.md", "experiments/results/README.md", "experiments/results/INDEX.md", "experiments/tasks/README.md"} <= set(paths))
        for r in reg["surfaces"]:
            p = ROOT / r["path"]
            self.assertTrue(p.resolve().is_relative_to(ROOT))
            self.assertTrue(p.is_file(), r["path"])
            self.assertIn(r["disposition"], {"updated", "checked_no_change"})
            self.assertTrue(r["reason"] and r["authority"] and r["workstreams"])
        self.assertNotIn("No measured results yet.", (RESULTS / "README.md").read_text(encoding="utf-8"))
    def test_history_links(self):
        for path in H.rglob("*.md"):
            for href in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if "://" not in href and not href.startswith("#"):
                    self.assertTrue((path.parent / href.split("#")[0]).exists(), f"{path}: {href}")
if __name__ == "__main__":
    unittest.main(verbosity=2)
