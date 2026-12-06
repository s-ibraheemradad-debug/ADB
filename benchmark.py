"""Exact vs HNSW on random normalised vectors. python benchmark.py"""
import time

import numpy as np

from rag import HNSW, exact_knn

N, DIM, NQ, K, M, SEED = 2000, 64, 10, 10, 8, 42


def main():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N, DIM))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.normal(size=(NQ, DIM))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    t = time.perf_counter()
    index = HNSW(X, M=M, seed=SEED)
    build = time.perf_counter() - t
    truth, times = [], []
    for q in Q:
        t = time.perf_counter()
        truth.append({i for i, _ in exact_knn(X, q, K)})
        times.append(time.perf_counter() - t)
    print(f"N={N} dim={DIM} queries={NQ} k={K} M={M} seed={SEED} (HNSW build {build:.2f}s, top layer {index.top})")
    print(f"{'setting':<12}{'recall@10':>11}{'mean ms/query':>16}")
    print(f"{'exact':<12}{1.0:>11.3f}{1000*np.mean(times):>16.3f}")
    for ef in (10, 50):
        rec, ts = [], []
        for q, tr in zip(Q, truth):
            t = time.perf_counter()
            got = {i for i, _ in index.search(q, K, ef)}
            ts.append(time.perf_counter() - t)
            rec.append(len(got & tr) / K)
        print(f"{'hnsw ef='+str(ef):<12}{np.mean(rec):>11.3f}{1000*np.mean(ts):>16.3f}")
    trace = []
    res = index.search(Q[0], K, 50, trace=trace)
    print("\nHNSW trace for query 0 (ef=50):")
    for line in trace:
        print("  " + line)
    print("  final (id, cosine):", [(i, round(s, 4)) for i, s in res])


if __name__ == "__main__":
    main()
