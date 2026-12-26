"""Tests hors ligne sur l'article fourni et contrôle de fidélité des citations."""
import unittest
from collections import Counter
from pathlib import Path

from maintidoc.extract import extract
from maintidoc.lexical import vector
from maintidoc.proof import Claim, verified


class Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = extract(Path("demo/attention.pdf").read_bytes())

    def test_structure(self):
        self.assertEqual(Counter(b.kind for b in self.blocks), {"text":143, "table":3, "image":3})
        self.assertEqual({b.page for b in self.blocks}, set(range(1,12)))
        self.assertEqual(len({b.key for b in self.blocks}), len(self.blocks))

    def test_table2(self):
        tables = [b for b in self.blocks if b.kind == "table"]
        self.assertEqual([b.page for b in tables], [6, 8, 9])
        self.assertRegex(tables[1].content, r"Transformer \(big\)\s+28\.4\s+41\.0")
        self.assertIn("base model", tables[1].content)
        self.assertNotIn("Label Smoothing", tables[1].content)
        self.assertTrue(tables[1].image.startswith(b"\x89PNG"))

    def test_figures(self):
        images = [b for b in self.blocks if b.kind == "image"]
        self.assertEqual([b.page for b in images], [3, 4, 4])
        self.assertIn("Multi-Head Attention", images[-1].content)
        self.assertTrue(all(b.image.startswith(b"\x89PNG") for b in images))

    def test_lexical_search(self):
        import numpy as np
        query = vector("Table 2 Transformer big BLEU EN-DE EN-FR translation training cost")
        tables = [b for b in self.blocks if b.kind == "table"]
        best = max(tables, key=lambda b: np.dot(query, vector(b.content)))
        self.assertEqual(best.page, 8)

    def test_quotes(self):
        src = {"a":{"body":"Transformer (big)     28.4     41.0"}}
        claims = [Claim(answer="28,4 et 41,0", source="a", quote="28.4  41.0"),
                  Claim(answer="42", source="a", quote="score 42"),
                  Claim(answer="28", source="absent", quote="28.4 41.0")]
        self.assertEqual(verified(claims,src),[claims[0].model_dump()])


if __name__ == "__main__":
    unittest.main()
