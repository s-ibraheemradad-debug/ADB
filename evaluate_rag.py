"""RAG evaluation. python evaluate_rag.py   (prints results; use --json for a machine-readable dump)"""
import argparse
import json
import os

from rag import KnowledgeLens

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "data", "guides")
CONFIGS = [(100, 20), (200, 40)]


def run(kl, q, k, method):
    res = kl.answer(q["question"], q.get("k", k), method)
    got = [h["chunk"].source for h in res["hits"]]
    exp = set(q["expected_sources"])
    cited = {c["source"] for c in res["citations"]}
    if not exp:
        ok = res["abstained"]
        verdict = "correct abstention" if ok else "WRONG: answered an unsupported question"
    else:
        hit = exp <= set(got)
        verdict = ("expected sources retrieved" if hit else "expected sources MISSING from top-k")
        verdict += "; answer cites expected source" if (cited & exp) and not res["abstained"] else "; no expected citation"
    return res, got, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="exact", choices=["exact", "hnsw"])
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    qs = json.load(open(os.path.join(HERE, "rag_questions.json"), encoding="utf-8"))
    kl = KnowledgeLens(DOCS, 100, 20)
    out = []
    print(f"## Five questions (chunk 100/20, method={a.method}, k={a.k}, {len(kl.chunks)} chunks)\n")
    for q in qs:
        res, got, verdict = run(kl, q, a.k, a.method)
        print(f"{q['id']} [{q['type']}] {q['question']}")
        print(f"  expected: {q['expected_sources'] or 'unsupported'}")
        print("  retrieved: " + "; ".join(f"{h['chunk'].id} ({h['score']:.3f})" for h in res["hits"]))
        if "coverage" in res:
            print(f"  evidence rule: top={res['top_score']:.3f} coverage={res['coverage']:.2f} -> {res['reason']}")
        else:
            print(f"  evidence rule: {res['reason']}")
        print("  answer: " + res["answer"].replace("\n", " "))
        print("  citations: " + (", ".join(f"[{c['ref']}] {c['id']}" for c in res["citations"]) or "none"))
        print("  check: " + verdict + "\n")
        out.append({"id": q["id"], "retrieved": [(h["chunk"].id, h["score"]) for h in res["hits"]],
                    "answer": res["answer"], "verdict": verdict})
    q = qs[0]
    print(f"## Comparison on {q['id']}: k = 2 vs 5, chunking 100/20 vs 200/40 (exact search, TF-IDF)\n")
    print(f"{'chunking':<10}{'k':<4}{'retrieved sources (rank order)':<70}{'abstained'}")
    for cs, ov in CONFIGS:
        kk = KnowledgeLens(DOCS, cs, ov)
        for k in (2, 5):
            res, got, _ = run(kk, q, k, "exact")
            srcs = ", ".join(f"{h['chunk'].id.split('/')[-2]}/{h['chunk'].id.split('/')[-1]}" for h in res["hits"])
            print(f"{str(cs)+'/'+str(ov):<10}{k:<4}{srcs:<70}{res['abstained']}")
            print(f"           answer: {res['answer'][:230]}")
    if a.json:
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
