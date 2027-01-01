"""Chronological template regression tests (no GPU, API, or SciPy required)."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "pipelines"))
from prepare_reposvul_input_temporal import prepare


class TemporalSplitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "source.jsonl"
        self.dst = Path(tmp.name) / "template.jsonl"

    def run_rows(self, rows):
        self.src.write_text("".join(json.dumps(row) + "\n" for row in rows))
        prepare(self.src, self.dst)
        return list(map(json.loads, self.dst.read_text().splitlines()))

    def test_prepared(self):
        rows = [dict(uid=f"reposvul_file_1_{i}", project="a", commit_id="a",
                     commit_date="2022-01-01T00:00:00Z", split="test", target=i % 2,
                     target_model_code="window", evidence=[i]) for i in range(10, 0, -1)]
        # Date, project, then SHA override numeric UID order among tied dates.
        for field, newer in [(None, None), ("commit_id", "b"), ("project", "B"),
                             ("commit_date", "2022-01-01T00:00:01Z")]:
            work = [dict(r) for r in rows]
            if field:
                work[-1][field] = newer
            out = self.run_rows(work)
            self.assertEqual([r['uid'] for r in out], [r['uid'] for r in work])
            self.assertEqual([r['uid'] for r in out if r['split'] == 'test'],
                             [work[-1 if field else 0]['uid']])
            self.assertEqual([r['uid'] for r in out if r['split'] == 'val'],
                             [work[0 if field else 1]['uid']])
            for r, orig in zip(out, work):
                self.assertEqual(dict(r, split=orig['split']), orig)

    def test_nested_generated_uids(self):
        root = dict(project="p", commit_id="a", commit_date="2022-01-01T00:00:00Z",
                    details=[dict(code_before="code", file_name=f"{i}.c", target=1) for i in range(11)])
        rows = self.run_rows([root])
        self.assertEqual([r['split'] for r in rows], ['train'] * 9 + ['val', 'test'])
        self.assertTrue(all(r['target_model_code'] == 'code' and r['target'] == 1 for r in rows))

    def test_invalid_input_preserves_prior_output(self):
        r = dict(uid="u", project="p", commit_id="c", commit_date="2022-01-01T00:00:00Z",
                 target=0, target_model_code="code")
        self.dst.write_text("previous")
        for rows in ([r, r], [dict(r, commit_date="2022-01-01")], []):
            with self.assertRaises(ValueError):
                self.run_rows(rows)
            self.assertEqual(self.dst.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
