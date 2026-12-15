"""Check the minimal shared-prompt compatibility layer."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from inner_loop_es.shared_adapter import prompt, source_record


class SharedAdapterChecks(unittest.TestCase):
    def test_prompt_matches_shared_edit_pair_serialization(self):
        particle = list(range(32))
        expected = "<inc> " + json.dumps(particle) + "\n"
        self.assertEqual(prompt(tuple(particle)), expected)

    def test_source_record_is_deterministic(self):
        # Only the schema is checked here; the real shared path is recorded in
        # each run summary by inner_loop.py.
        record = source_record(Path(__file__))
        self.assertEqual(record["path"], str(Path(__file__).resolve()))
        self.assertEqual(len(record["sha256"]), 64)
        self.assertIn("difference", record)


if __name__ == "__main__":
    unittest.main()
