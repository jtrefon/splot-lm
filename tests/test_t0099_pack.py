"""T0099 lossless sliding-window packing, oracle and schedule tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import t0099_pack as pack


def make_store(root, specs):
    tokens = []
    bytes_ = []
    entries = []
    offset = 0
    for doc_id, length, language, domain in specs:
        values = np.arange(3, 3 + length, dtype=np.uint16)
        byte_lengths = np.ones(length, dtype=np.uint8)
        tokens.append(values)
        bytes_.append(byte_lengths)
        entries.append({
            "doc_id": doc_id, "offset": offset, "tokens": length,
            "bytes": length, "language": language, "domain": domain,
            "source": "test", "split": "corpus", "family": doc_id,
            "split_family": doc_id, "sha256": "0" * 64})
        offset += length
    all_tokens = np.concatenate(tokens)
    all_bytes = np.concatenate(bytes_)
    (root / "tokens.u16").write_bytes(all_tokens.tobytes())
    (root / "bytes.u8").write_bytes(all_bytes.tobytes())
    index = {
        "schema": pack.TOKEN_INDEX_SCHEMA,
        "tokenizer_artifact_sha256": "a" * 64,
        "corpus_manifest_sha256": "b" * 64,
        "tokens_u16_sha256": "c" * 64,
        "bytes_u8_sha256": "d" * 64,
        "documents": len(entries), "tokens": offset, "bytes": offset,
        "bytes_per_token": 1.0, "entries": entries,
    }
    pack.write_json(root / "token-index.json", index)
    return index


class WindowOracleTests(unittest.TestCase):
    def check_document(self, length, stage_length):
        tokens = np.arange(3, 3 + length, dtype=np.uint16)
        byte_lengths = np.ones(length, dtype=np.uint8)
        start = 0
        spans = []
        while start < length:
            size = min(stage_length, length - start)
            window = pack.build_window(
                tokens, byte_lengths, stage_index=0,
                window_index=start, doc_id="doc", source_offset=start,
                target_tokens=size, length=stage_length,
                source_length=length)
            detail = pack.compare_window(window, tokens, byte_lengths)
            self.assertTrue(detail["passed"], (length, stage_length, start,
                                               detail["checks"]))
            spans.append((start, start + size))
            start += size
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], length)
        for (_, end), (next_start, _) in zip(spans, spans[1:]):
            self.assertEqual(end, next_start)

    def test_edge_documents(self):
        for length in (1, 2, 3, 4, 5, 10, 511, 512, 513, 1023, 1024, 1025):
            for stage_length in (512, 1024):
                self.check_document(length, stage_length)

    def test_long_document_not_truncated(self):
        # 20k tokens must produce a complete cover at T512, unlike the T0097
        # 8192-token document cap.
        length = 20_000
        tokens = np.arange(3, 3 + length, dtype=np.uint16)
        byte_lengths = np.ones(length, dtype=np.uint8)
        covered = 0
        for start in range(0, length, 512):
            size = min(512, length - start)
            window = pack.build_window(
                tokens, byte_lengths, stage_index=0, window_index=start,
                doc_id="long", source_offset=start, target_tokens=size,
                length=512, source_length=length)
            detail = pack.compare_window(window, tokens, byte_lengths)
            self.assertTrue(detail["passed"])
            covered += window.content_tokens
        self.assertEqual(covered, length)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_store(self.root, [
            ("doc-a", 10, "en", "prose"),
            ("doc-b", 1200, "pl", "prose"),
            ("doc-c", 513, "en", "technical"),
            ("doc-d", 9000, "en", "prose"),
        ])

    def test_freeze_and_verify(self):
        schedule = pack.freeze_schedule(
            self.root, self.root / "schedule.json",
            stages=((512, 5000, 1), (1024, 5000, 2)))
        self.assertEqual(schedule["plan_sha256"],
                         pack.digest(schedule["identity"]))
        self.assertEqual([row["length"] for row in schedule["stages"]],
                         [512, 1024])
        for row in schedule["stages"]:
            self.assertEqual(row["content_tokens"],
                             row["target_content_tokens"])
        report = pack.verify_packing(self.root,
                                     self.root / "schedule.json")
        self.assertTrue(report["all_passed"])

    def test_schedule_identity_tamper_rejected(self):
        pack.freeze_schedule(self.root, self.root / "schedule.json",
                             stages=((512, 5000, 1),))
        schedule = json.loads(
            (self.root / "schedule.json").read_text())
        schedule["stages"][0]["content_tokens"] += 1
        (self.root / "schedule.json").write_text(json.dumps(schedule))
        with self.assertRaises(pack.PackError):
            pack.verify_packing(self.root, self.root / "schedule.json")

    def test_cursor_roundtrip(self):
        schedule = pack.freeze_schedule(
            self.root, self.root / "schedule.json", stages=((512, 5000, 1),))
        store = pack.TokenStore(self.root)
        stage = schedule["stages"][0]
        zero = {"plan_sha256": schedule["plan_sha256"], "stage_index": 0,
                "doc_position": 0, "offset": 0, "window_index": 0,
                "consumed_content_tokens": 0}
        zero["cursor_sha256"] = pack.digest(zero)
        self.assertTrue(pack.validate_cursor(
            store, store.index, stage_index=0, length=512, seed=1,
            target_tokens=stage["content_tokens"], cursor=zero)["passed"])
        windows = list(pack.iter_stage(
            store, store.index, stage_index=0, length=512, seed=1,
            target_tokens=stage["content_tokens"]))
        order = pack.document_order(store.index, 1, split="corpus")
        order_index = {entry["doc_id"]: index
                       for index, entry in enumerate(order)}
        window = windows[2]
        end = window.source_offset + window.target_tokens
        entry = store.entries[window.doc_id]
        cursor = {"plan_sha256": schedule["plan_sha256"], "stage_index": 0,
                  "doc_position": (order_index[window.doc_id] + 1
                                   if end >= entry["tokens"]
                                   else order_index[window.doc_id]),
                  "offset": 0 if end >= entry["tokens"] else end,
                  "window_index": 3,
                  "consumed_content_tokens": sum(
                      item.content_tokens for item in windows[:3])}
        cursor["cursor_sha256"] = pack.digest(cursor)
        result = pack.validate_cursor(
            store, store.index, stage_index=0, length=512, seed=1,
            target_tokens=stage["content_tokens"], cursor=cursor)
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
