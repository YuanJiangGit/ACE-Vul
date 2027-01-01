"""Repository navigation and evidence workflow checks using a local Git fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from openclaw_evidence import repository_evidence
from repository_lookup import LookupSession, repository_url, snapshot, source_index


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "origin"
        self.repo.mkdir()

        def git(*args):
            return subprocess.check_output(["git", "-c", "user.name=fixture", "-c",
                                           "user.email=fixture@example.invalid", *args],
                                          cwd=self.repo, text=True).strip()

        git("init", "-q")
        examples = {
            "c/from.c": "int caller(void) { return helper(); }",
            "c/to.c": "int helper(void) { return 7; }",
            "cpp/from.cpp": "int invoke() { return ns::work(); }",
            "cpp/to.C": "namespace ns { int work() { return 2; } }",
            "java/App.java": "class App { int run() { return Lib.calc(); } }",
            "java/Lib.java": "class Lib { static int calc() { return 3; } }",
            "python/app.py": "import util\ndef launch():\n    return util.total()",
            "python/util.py": "def total():\n    return 4",
        }
        for name, text in examples.items():
            path = self.repo / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(text + "\n")
        (self.repo / 'link.c').symlink_to('c/to.c')
        git("add", ".")
        git("commit", "-qm", "base")
        self.parent = git("rev-parse", "HEAD")
        (self.repo / "python/util.py").write_text("def total():\n    return 9\n")
        git("commit", "-qam", "update")
        self.row = {"repo_url": str(self.repo), "commit_id": git("rev-parse", "HEAD"),
                    "target_file": "python/app.py"}

    def test_four_languages(self):
        directory, sha = snapshot(self.row, self.tmp / "cache", 20)
        self.assertEqual(sha, self.parent)
        index = source_index(directory, sha, 10000, 20)
        for a, caller, b, callee in [
            ("c/from.c", "caller", "c/to.c", "helper"),
            ("cpp/from.cpp", "invoke", "cpp/to.C", "work"),
            ("java/App.java", "run", "java/Lib.java", "calc"),
            ("python/app.py", "launch", "python/util.py", "total"),
        ]:
            with self.subTest(caller=caller):
                self.assertIn(a, [x["file_path"] for x in index.lookup("find_callers", b, callee)])
                self.assertIn(b, [dest["file_path"] for site in index.lookup("find_callees", a, caller)
                                  for dest in site["candidates"]])
        session = LookupSession(index, "python/app.py", 1, 1000)
        with self.assertRaises(ValueError):
            session.span("python/util.py", 1, 2)
        self.assertIn("return 4", session.read("python/util.py", 1, 2)["code"])
        for path in ("link.c", "../outside.py", ".git/config"):
            with self.assertRaises(ValueError):
                index.source(path)
        explicit = self.row["commit_id"]
        self.assertEqual(explicit, snapshot(dict(self.row, snapshot_sha=explicit), self.tmp / "cache", 20)[1])
        self.assertEqual(repository_url({"codeLink": "https://github.com/fixture/demo/commit/" + sha}),
                         "https://github.com/fixture/demo")

    def test_rejects_invalid_final_graphs(self):
        cache = self.tmp / "cache"
        directory, sha = snapshot(self.row, cache, 20)
        index = source_index(directory, sha, 10000, 20)
        args = SimpleNamespace(repo_cache=cache, git_timeout=20, max_file_bytes=10000,
                               agent_max_related_files=1, max_file_chars=1000,
                               risk_region_max_chars=1000, agent_timeout=10, repo_turns=1,
                               openclaw_bin="openclaw", model="fixture")
        base = dict(evidence_id="a", file_path="python/app.py", source_start_line=1,
                    source_end_line=1)
        other = dict(base, evidence_id="b", source_start_line=3, source_end_line=3)
        edge = dict(source="a", target="b", relation="Control Flow")
        for node, edges, error in [
            (dict(other, file_path="python/util.py"), [edge], "Read the complete span"),
            (dict(other, code_snippet="invented"), [edge], "differs from cited source"),
            (dict(other, evidence_type="target"), [edge], "target node is reserved"),
            (dict(base, evidence_id="b"), [edge], "distinct evidence nodes"),
            (other, [dict(edge, target="unknown")], "invalid OpenClaw edge endpoint"),
            (other, [], "not connected"),
        ]:
            answer = dict(risk_regions=[dict(start_line=1, end_line=3)],
                          evidence=[base, node], edges=edges)
            completed = subprocess.CompletedProcess([], 0, json.dumps(answer), "")
            with self.subTest(error=error), patch("openclaw_evidence.snapshot", return_value=(directory, sha)), \
                    patch("openclaw_evidence.source_index", return_value=index), \
                    patch.object(index, "source", return_value=(self.repo / "python/app.py").read_text()), \
                    patch("openclaw_evidence.subprocess.run", return_value=completed):
                with self.assertRaisesRegex(ValueError, error):
                    repository_evidence(self.row, args)

    def test_workflow_and_graph_repair(self):
        # The fake CLI requests both tools, opens the discovered file, then
        # corrects a disconnected graph using the validation feedback.
        agent = self.tmp / "openclaw"
        agent.write_text("#!" + sys.executable + "\n" + '''
import json, sys
assert sys.argv[1:4] == ["infer","model","run"]
prompt = sys.argv[sys.argv.index("--prompt")+1]
assert "fixture-private-label" not in prompt and "return 9" not in prompt
if '"call":' not in prompt:
    result = {"tool_calls":[{"tool":"find_callees","symbol":"launch"}]}
elif '"candidates":' in prompt and '"tool": "open_file"' not in prompt:
    result = {"tool_calls":[{"tool":"open_file","file_path":"python/util.py","start_line":1,"end_line":2},
                            {"tool":"find_callers","file_path":"python/util.py","symbol":"total"}]}
else:
    result = {"risk_regions":[{"start_line":2,"end_line":3}],"evidence":[
        {"evidence_id":"a","file_path":"python/app.py","source_start_line":2,"source_end_line":3},
        {"evidence_id":"b","file_path":"python/util.py","source_start_line":1,"source_end_line":2}]}
    if "validation_error" in prompt:
        result["edges"]=[{"source":"a","target":"b","relation":"Control Flow"}]
print(json.dumps({"text":json.dumps(result)}))
''')
        agent.chmod(0o700)
        raw = self.tmp / "raw.jsonl"
        raw.write_text(json.dumps({**self.row, "project":"fixture/demo", "patch":"fixture-private-label",
                                   "details":[{"file_name":"python/app.py", "target":1,
                                               "code_before":(self.repo / "python/app.py").read_text()}]}))
        result = self.tmp / "built.jsonl"
        cmd = [str(ROOT / "entry.sh"), "evidence", "--input", str(raw), "--output", str(result),
               "--work-dir", str(self.tmp / "work"), "--split-strategy", "stratified",
               "--openclaw-bin", str(agent), "--repo-cache", str(self.tmp / "cache")]
        subprocess.run(cmd, env=dict(os.environ, ROLE_MODE="learned", PYTHON_BIN=sys.executable),
                       check=True, capture_output=True, text=True)
        row = json.loads(result.read_text())
        self.assertEqual(row["generation"]["repository_context"]["context_snapshot"], self.parent)
        self.assertEqual(row["evidence"][1]["commit_id"], self.parent)
        self.assertEqual(row["evidence"][1]["code_snippet"], "def total():\n    return 4")
        self.assertEqual(row["evidence"][1]["source_start_line"], 1)
        self.assertEqual(row["evidence"][1]["span_verification"]["verified"], True)
        self.assertEqual([(e["source"],e["target"],e["relation"]) for e in row["graph_edges"]],
                         [("s1_e1","s1_e2","Control Flow")])
        self.assertIn("return util.total()", row["target_model_code"])


if __name__ == "__main__":
    unittest.main()
