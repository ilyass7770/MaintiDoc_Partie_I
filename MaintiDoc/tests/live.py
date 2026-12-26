"""Recette d'intégration à lancer dans le conteneur app après le premier démarrage."""
import unittest
from pathlib import Path

from maintidoc import db
from maintidoc.agent import ask
from maintidoc.extract import doc_id
from maintidoc.ingest import ingest


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path("demo/attention.pdf").read_bytes()
        cls.key = doc_id(data)
        assert ingest(data, "attention.pdf") == cls.key

    def test_neural_index(self):
        with db.connection() as c:
            n = c.execute("SELECT count(*) AS n FROM passages WHERE doc=%s", (self.key,)).fetchone()["n"]
            self.assertGreaterEqual(n, 149)
            n = c.execute("""SELECT count(*) AS n FROM blocks WHERE doc=%s AND kind='image'
                             AND visual IS NOT NULL AND length(description)>0""", (self.key,)).fetchone()["n"]
            self.assertEqual(n, 3)

    def test_table(self):
        hits = db.search(self.key, "table", "Scores BLEU du grand modèle", "Transformer big BLEU")
        self.assertIn(8, [h["page"] for h in hits])
        claims, _, trace = ask(self.key, "D’après le tableau 2, quels scores BLEU obtient Transformer (big) en EN-DE et EN-FR ?")
        answer = " ".join(c["answer"] for c in claims).replace(",", ".")
        self.assertIn("28.4", answer)
        self.assertRegex(answer, r"\b41(?:\.0)?\b")
        self.assertTrue(any(db.evidence(self.key, c["source"])["page"] == 8 for c in claims))
        self.assertTrue(any(t["outil"] == "table" for t in trace))

    def test_photo(self):
        png = bytes(db.evidence(self.key, "p3-image-1")["preview"])
        hits = db.search(self.key, "image", "architecture du Transformer", "", png)
        self.assertEqual(hits[0]["id"], "p3-image-1")

    def test_abstention(self):
        claims, clarification, _ = ask(self.key, "Que signifie le voyant orange sur ma presse hydraulique ?")
        self.assertFalse(claims)
        self.assertTrue(clarification)


if __name__ == "__main__":
    unittest.main()
