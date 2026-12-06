"""KnowledgeLens CLI.  python main.py "question" --method hnsw -k 3 --diagnostic"""
import argparse
import os

from rag import KnowledgeLens, format_result

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description="Semantic search + RAG over the CSAI302 lab guides")
    p.add_argument("question")
    p.add_argument("--docs", default=os.path.join(HERE, "data", "guides"), help="folder with the .md guides")
    p.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=20)
    p.add_argument("--min-sim", type=float, default=0.15, help="minimum cosine similarity of the top chunk")
    p.add_argument("--min-cov", type=float, default=0.3, help="minimum weighted question-term coverage")
    p.add_argument("--max-unseen", type=int, default=1, help="abstain if more question terms than this never occur in the guides")
    p.add_argument("--ef", type=int, default=50)
    p.add_argument("-M", type=int, default=8)
    p.add_argument("--diagnostic", action="store_true", help="show retrieval, rule, prompt, answer, citations")
    p.add_argument("--debug-prompt", action="store_true", help="print the full prompt before the answer")
    a = p.parse_args()
    kl = KnowledgeLens(a.docs, a.chunk_size, a.overlap, a.method, a.M)
    res = kl.answer(a.question, a.k, a.method, a.ef, a.min_sim, a.min_cov, a.max_unseen)
    if a.debug_prompt and not a.diagnostic:
        print("--- PROMPT ---\n" + res["prompt"] + "\n--------------")
    print(format_result(res, a.diagnostic))


if __name__ == "__main__":
    main()
