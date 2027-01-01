"""Offline checks for single-evidence generation and training alignment."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "pipelines"))
import generate_jev_roles as jev


def response(support):
    probabilities = {"contradiction": 1 - support, "support": support}
    reply = Mock(status_code=200)
    reply.json.return_value = {"answers": {"role": {"probabilities": probabilities}}}
    return reply


class RoleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name) / "samples.jsonl"
        self.out = Path(directory.name) / "roles.json"
        self.sample = {
            "uid": "a", "target_model_code": "target", "file_code": "first\nsecond",
            "target": 1, "split": "train", "patch": "private patch",
            "evidence": [
                {"evidence_id": "skip", "evidence_type": "target", "code_snippet": "first"},
                {"evidence_id": "x", "code_snippet": "first", "description": "untrusted"},
                {"evidence_id": "absent", "code_snippet": "filtered"},
                {"evidence_id": "y", "code_snippet": "second"},
            ],
        }
        self.data.write_text(json.dumps(self.sample) + "\n")
        key = patch.dict(os.environ, TYPESAFE_API_KEY="test-key")
        key.start()
        self.addCleanup(key.stop)
        api = patch.object(jev.requests, "post")
        self.post = api.start()
        self.addCleanup(api.stop)

    def generate(self, model="jev-latest"):
        jev.generate(self.data, self.out, model, 1)
        return json.loads(self.out.read_text())

    def test_single_node_requests_and_cache(self):
        self.post.side_effect = [response(0.75), response(0.25)]
        self.data.write_text("\n".join(json.dumps(dict(self.sample, uid=k, split=k))
                                       for k in ("train", "val", "test")))
        result = self.generate()
        self.assertEqual(self.post.call_count, 2)
        for call, snippet in zip(self.post.call_args_list, ["first", "second"]):
            body = call.kwargs["json"]
            self.assertEqual(set(body["questions"]), {"role"})
            self.assertEqual(body["state"].split("TARGET CODE:\n")[1],
                             "target\n\nEVIDENCE CODE:\n" + snippet)
            self.assertNotIn("untrusted", str(body))
            self.assertNotIn("private patch", str(body))
        for record in result.values():
            self.assertEqual(record["node_ids"], ["target", "agent_x", "agent_y"])
            self.assertEqual(record["pool_mask"], [False, True, True])
            self.assertEqual(record["roles"], [[0, 0], [0.75, 0.25], [0.25, 0.75]])
        os.environ.pop("TYPESAFE_API_KEY")
        self.assertEqual(self.generate(), result)
        with self.assertRaisesRegex(ValueError, "TYPESAFE_API_KEY"):
            self.generate("other-model")
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(json.loads(self.out.read_text()), result)

    def test_failure_and_resume(self):
        self.post.side_effect = [response(0.75), Mock(status_code=401)]
        with self.assertRaisesRegex(RuntimeError, "401"):
            self.generate()
        self.assertFalse(self.out.exists())
        self.post.side_effect = [response(0.25)]
        result = self.generate()
        self.assertEqual(self.post.call_count, 3)
        self.assertEqual(result["a"]["roles"][2], [0.25, 0.75])
        self.data.write_text(json.dumps(dict(self.sample, target_model_code="updated")))
        self.post.side_effect = [response(0.5), response(0.5)]
        self.assertNotEqual(self.generate()["a"]["fingerprint"], result["a"]["fingerprint"])
        self.assertEqual(self.post.call_count, 5)

    def test_empty_graph_and_malformed_answers(self):
        self.data.write_text(json.dumps(dict(self.sample, evidence=[])))
        self.assertEqual(self.generate()["a"]["roles"], [[0, 0]])
        self.post.assert_not_called()
        for values in ([0, 0], [0.1, 0.8], [float("nan"), 0], [2, -1], [True, False]):
            with self.assertRaises(ValueError):
                jev.validate_pair(values)

    def test_training_loader(self):
        try:
            from evidence_trainer import EvidenceDataset, attach_inputs, collate_fn
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                self.skipTest("PyTorch is required for the training loader")
            raise
        self.post.side_effect = [response(0.75), response(0.25)]
        result = self.generate()
        sample = jev.normalize_sample(self.sample)
        attach_inputs(Mock(role_mode="jev", roles=self.out), [sample])
        batch = collate_fn([EvidenceDataset([sample])[0]])
        self.assertEqual(batch["external_roles"][0].tolist(), result["a"]["roles"])
        sample["function"] = "changed"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            EvidenceDataset([sample])[0]


if __name__ == "__main__":
    unittest.main()
