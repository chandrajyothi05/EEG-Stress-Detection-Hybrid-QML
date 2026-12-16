"""Tests that every static research-content record carries provenance."""

from __future__ import annotations

import unittest

from demo.ui import content


class ContentSourceTagTests(unittest.TestCase):
    def test_every_content_record_has_a_non_empty_source(self) -> None:
        self.assertTrue(content.SOURCE_TAGGED_COLLECTIONS)
        for collection_index, collection in enumerate(content.SOURCE_TAGGED_COLLECTIONS):
            with self.subTest(collection=collection_index):
                self.assertTrue(collection)
                for entry_index, entry in enumerate(collection):
                    with self.subTest(entry=entry_index):
                        self.assertIsInstance(entry, dict)
                        self.assertIsInstance(entry.get("source"), str)
                        self.assertTrue(entry["source"].strip())


if __name__ == "__main__":
    unittest.main()
