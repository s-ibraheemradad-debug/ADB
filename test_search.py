"""Run: python -m pytest -q   or   python test_search.py"""
import os
import unittest

import numpy as np

from rag import HNSW, INSUFFICIENT, KnowledgeLens, chunk_document, cosine_similarity, exact_knn

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guides")


def unit_vectors(n=300, d=32, seed=1):
    X = np.random.default_rng(seed).normal(size=(n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kl = KnowledgeLens(DOCS, 100, 20)

    def test_exact_ranking(self):
        X = unit_vectors()
        q = X[7] * 3.0                      # same direction as vector 7 -> cosine 1
        res = exact_knn(X, q, 5)
        self.assertEqual(res[0][0], 7)
        self.assertAlmostEqual(res[0][1], 1.0)
        scores = [s for _, s in res]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({i for i, _ in res}), 5)
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0]), np.array([0, 1.0])), 0.0)

    def test_hnsw_results(self):
        X = unit_vectors()
        idx = HNSW(X, M=8, seed=3)
        self.assertEqual(len(idx.graph[0]), len(X))          # every vector is on layer 0
        res = idx.search(X[11], k=10, ef=50)
        self.assertEqual(res[0][0], 11)                       # finds an indexed point itself
        self.assertEqual(len({i for i, _ in res}), 10)        # distinct
        truth = {i for i, _ in exact_knn(X, X[11], 10)}
        self.assertGreaterEqual(len({i for i, _ in res} & truth), 5)
        self.assertEqual(HNSW(X, M=8, seed=3).level, idx.level)   # fixed seed -> same levels

    def test_chunking(self):
        text = "# Title\n" + " ".join(f"w{i}" for i in range(250))
        ch = chunk_document(text, "x.md", 100, 20)
        self.assertEqual(len(ch), 3)
        self.assertEqual(ch[0].text.split()[80:100], ch[1].text.split()[:20])   # overlap = 20
        self.assertTrue(all(c.text.strip() for c in ch))
        self.assertEqual(len({c.id for c in ch}), len(ch))
        self.assertEqual(ch[0].heading, "Title")
        self.assertEqual(chunk_document("", "e.md", 100, 20), [])
        self.assertEqual(chunk_document("\n\n   \n", "b.md", 100, 20), [])

    def test_citation_validity(self):
        res = self.kl.answer("What does the redo phase of ARIES replay, and when is a log record skipped?", k=3)
        self.assertFalse(res["abstained"])
        ids = {h["chunk"].id for h in res["hits"]}
        self.assertTrue(res["citations"])
        for c in res["citations"]:
            self.assertIn(c["id"], ids)                        # resolves to a retrieved chunk
            self.assertEqual(res["hits"][c["ref"] - 1]["chunk"].id, c["id"])

    def test_rag_abstention(self):
        for q in ["What is a good recipe for chocolate cake?", "???", ""]:
            res = self.kl.answer(q, k=3)
            self.assertTrue(res["abstained"], q)
            self.assertEqual(res["answer"], INSUFFICIENT)
            self.assertEqual(res["citations"], [])

    def test_prompt_contains_numbered_context(self):
        res = self.kl.answer("What does the redo phase of ARIES replay?", k=2)
        self.assertIn("[1]", res["prompt"])
        self.assertIn("ONLY", res["prompt"])

    def test_hnsw_method_in_rag(self):
        res = self.kl.answer("What does the redo phase of ARIES replay?", k=3, method="hnsw")
        self.assertTrue(res["hits"])


if __name__ == "__main__":
    unittest.main()
