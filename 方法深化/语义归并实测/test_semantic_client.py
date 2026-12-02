"""Offline tests for strict semantic protocol and HTTP retry accounting."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import semantic_client as client

MOCK_URL = "https://model.example.test/v1/chat/completions"
MOCK_MODEL = "mock-semantic-model"

def pair(key="p01", n=3, m=3):
    return {"id": key,
            "left": {"goal": "compare supplier offers", "operations": [f"L{i}" for i in range(n)],
                     "source": "should not be transmitted"},
            "right": {"goal": "select supplier by comparison", "operations": [f"R{i}" for i in range(m)],
                      "reference_label": "should not be transmitted"},
            "source_id": "must be discarded"}


def row(key, decision="same", alignment=None, reason="shared goal and operation order"):
    return {"id": key, "decision": decision,
            "alignment": [[0, 0], [2, 2]] if alignment is None else alignment, "reason": reason}


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, limit):
        return self.payload[:limit]


class FakeOpener:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def open(self, req, timeout):
        self.requests.append((req, timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(json.dumps(reply).encode("utf-8"))


def reply(rows, usage=None):
    return {"model": MOCK_MODEL,
            "choices": [{"message": {"content": json.dumps({"judgments": rows})},
                         "finish_reason": "stop"}],
            "usage": usage}


class SemanticClientTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"SEMANTIC_MODEL_URL": MOCK_URL,
                                      "SEMANTIC_MODEL": MOCK_MODEL})
        env.start()
        self.addCleanup(env.stop)

    def test_input_drops_provenance_and_labels(self):
        payload = json.loads(client.build_messages([pair()])[1]["content"])
        self.assertEqual(set(payload["pairs"][0]), {"id", "left", "right"})
        self.assertEqual(set(payload["pairs"][0]["left"]), {"goal", "operations"})
        self.assertNotIn("reference_label", json.dumps(payload))

    def test_complete_output(self):
        output = client.parse_judgments(json.dumps({"judgments": [
            row("p01"), row("p02", "different", [])]}), [pair(), pair("p02")])
        self.assertEqual(output["validation"]["valid"], 2)
        self.assertEqual(output["judgments"][1]["decision"], "different")

    def test_missing_unknown_and_duplicate_are_explicit(self):
        output = client.parse_judgments(json.dumps({"judgments": [
            row("p01"), row("p01"), row("p88")]}), [pair(), pair("p02")])
        self.assertEqual(output["validation"]["duplicate_ids"], 1)
        self.assertEqual(output["validation"]["unknown_ids"], 1)
        self.assertEqual(output["validation"]["missing"], 1)
        self.assertEqual([x["decision"] for x in output["judgments"]], ["uncertain", "uncertain"])
        self.assertEqual([x["validation_status"] for x in output["judgments"]], ["invalid", "missing"])

    def test_truncated_output_salvages_only_complete_rows(self):
        text = '{"judgments":[' + json.dumps(row("p01")) + ',{"id":"p02","decision":"same"'
        output = client.parse_judgments(text, [pair(), pair("p02")])
        self.assertEqual(output["validation"]["parse_status"], "partial")
        self.assertEqual(output["judgments"][0]["decision"], "same")
        self.assertEqual(output["judgments"][1]["validation_status"], "missing")

    def test_index_bounds_monotonicity_and_cardinality(self):
        for alignment in ([[0, 0], [1, 3]], [[1, 2], [2, 1]], [[True, 0], [2, 2]],
                          [[-1, 0], [2, 2]], [[0, 0]], [[0, 0], [0, 1]]):
            with self.subTest(alignment=alignment):
                out = client.parse_judgments(json.dumps({"judgments": [row("p01", alignment=alignment)]}), [pair()])
                self.assertEqual(out["judgments"][0]["validation_status"], "invalid")
                self.assertEqual(out["judgments"][0]["decision"], "uncertain")

    def test_single_operation_and_partial(self):
        out = client.parse_judgments(json.dumps({"judgments": [row("p01", alignment=[[0, 0]])]}), [pair(n=1, m=2)])
        self.assertEqual(out["judgments"][0]["decision"], "same")
        out = client.parse_judgments(json.dumps({"judgments": [row("p01", "partial", [])]}), [pair()])
        self.assertEqual(out["judgments"][0]["validation_status"], "invalid")

    def test_retry_usage_and_request_schema(self):
        fake = FakeOpener([URLError("mock"), reply([row("p01")],
                          {"prompt_tokens": 200, "completion_tokens": 31, "total_tokens": 231})])
        delays = []
        out = client.judge_batch([pair()], "mock-key", _opener=fake, _sleep=delays.append)
        self.assertEqual(out["model_calls"], 2)
        self.assertEqual(out["usage"]["total_tokens"], 231)
        self.assertEqual(out["validation"]["valid"], 1)
        self.assertEqual(len(delays), 1)
        req = fake.requests[-1][0]
        p = json.loads(req.data)
        self.assertEqual(p["temperature"], 0)
        self.assertIs(p["stream"], False)
        self.assertEqual(p["model"], MOCK_MODEL)
        self.assertNotIn("mock-key", json.dumps(out))

    def test_auth_error_no_retry_no_usage(self):
        exc = HTTPError(MOCK_URL, 401, "mock auth error", {}, io.BytesIO(b"private response"))
        fake = FakeOpener([exc])
        out = client.judge_batch([pair()], "mock-key", _opener=fake, _sleep=lambda _: None)
        self.assertEqual(out["model_calls"], 1)
        self.assertEqual(out["http_status"], 401)
        self.assertIsNone(out["usage"]["total_tokens"])
        self.assertEqual(out["judgments"][0]["validation_status"], "missing")
        self.assertNotIn("private response", json.dumps(out))

    def test_redirect_blocked_and_endpoint_restricted(self):
        exc = HTTPError(MOCK_URL, 302, "redirect", {"Location": "https://other.example/"},
                        io.BytesIO(b""))
        out = client.judge_batch([pair()], "mock-key", _opener=FakeOpener([exc]), _sleep=lambda _: None)
        self.assertEqual(out["model_calls"], 1)
        self.assertEqual(out["http_status"], 302)
        with self.assertRaises(ValueError):
            client.judge_batch([pair()], "mock-key", base_url="https://other.example/chat/completions")

    def test_exact_endpoint_and_explicit_configuration(self):
        for url in ("http://model.example.test/v1/chat/completions",
                    "https://model.example.test/v2/chat/completions",
                    MOCK_URL + "?other=1",
                    "https://user@model.example.test/v1/chat/completions"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                client.judge_batch([pair()], "mock-key", base_url=url, _opener=FakeOpener([]))
        with patch.dict(os.environ, {"SEMANTIC_MODEL_URL": ""}), self.assertRaises(ValueError):
            client.judge_batch([pair()], "mock-key", _opener=FakeOpener([]))
        with patch.dict(os.environ, {"SEMANTIC_MODEL": ""}), self.assertRaises(ValueError):
            client.judge_batch([pair()], "mock-key", _opener=FakeOpener([]))

    def test_optional_private_literal_terms(self):
        from run_semantic_experiment import sanitize
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "example_terms.json"
            f.write_text(json.dumps(["Example+Subject", "Example+SubjectLong"]), encoding="utf-8")
            with patch.dict(os.environ, {"SEMANTIC_REDACTION_TERMS_FILE": str(f)}):
                self.assertEqual(sanitize("Review Example+SubjectLong contract"), "Review [业务主体] contract")
                self.assertEqual(sanitize("Review Example Subject contract"), "Review Example Subject contract")

if __name__ == "__main__":
    unittest.main()
