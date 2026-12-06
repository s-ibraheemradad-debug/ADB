"""KnowledgeLens core: chunking, TF-IDF embeddings, exact k-NN, simplified HNSW, RAG."""
import heapq
import math
import os
import re
import random
from dataclasses import dataclass

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOP = set("""a an the of to in on for and or is are was were be been it this that these those with as at by from
what which who how why when where do does did can could should would i you we they he she not no yes if then than
into about over under between so such there their its your our my me us will shall may might must have has had
using use used via per each any all more most""".split())


# ---------------------------------------------------------------- chunking
@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def stem(t):
    """Very light suffix stripping so 'writes/writers/writing' share a stem."""
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ers", ""), ("er", ""), ("ed", ""), ("es", ""), ("s", "")):
        if t.endswith(suf) and len(t) - len(suf) >= 4 - (1 if rep else 0) and not t.endswith("ss"):
            return t[: len(t) - len(suf)] + rep
    return t


def tokenize(text):
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


def list_markdown(root):
    out = []
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".md"):
                out.append(os.path.join(dp, f))
    return sorted(out)


def chunk_document(text, source, chunk_size=100, overlap=20):
    """Split one Markdown file into word chunks with overlap; keep the nearest heading."""
    if chunk_size <= 0 or not (0 <= overlap < chunk_size):
        raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
    words = []  # (word, heading)
    heading = ""
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = re.match(r"^#{1,6}\s+(.*)", line) if not in_code else None
        if m:
            heading = m.group(1).strip()
        parts = line.split()
        for j, w in enumerate(parts):
            words.append((w, heading, j == len(parts) - 1))
    chunks, step, i = [], chunk_size - overlap, 0
    while i < len(words):
        part = words[i:i + chunk_size]
        body = "".join(w + ("\n" if eol else " ") for w, _, eol in part).strip()
        if body:  # never index empty chunks
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, part[0][1], body))
        if i + chunk_size >= len(words):
            break
        i += step
    return chunks


def load_chunks(root, chunk_size=100, overlap=20):
    chunks = []
    for path in list_markdown(root):
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        chunks.extend(chunk_document(text, rel, chunk_size, overlap))
    return chunks


# ---------------------------------------------------------------- embeddings
class TfidfEmbedder:
    """Sublinear TF-IDF, L2-normalised. Same model embeds passages and queries."""

    def fit(self, texts):
        df = {}
        toks = [tokenize(t) for t in texts]
        for ts in toks:
            for t in set(ts):
                df[t] = df.get(t, 0) + 1
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1.0
        return self

    def embed(self, text):
        v = np.zeros(len(self.vocab))
        for t in tokenize(text):
            i = self.vocab.get(t)
            if i is not None:
                v[i] += 1
        nz = v > 0
        v[nz] = (1 + np.log(v[nz])) * self.idf[nz]
        n = np.linalg.norm(v)
        return v / n if n > 0 else v  # zero vector = "no usable embedding"

    def embed_many(self, texts):
        return np.vstack([self.embed(t) for t in texts])


# ---------------------------------------------------------------- exact search
def cosine_similarity(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def exact_knn(vectors, query, k):
    """Compare the query with every vector. Returns [(index, cosine)] best first."""
    norms = np.linalg.norm(vectors, axis=1)
    qn = np.linalg.norm(query)
    if qn == 0:
        return []
    sims = (vectors @ query) / np.where(norms == 0, 1, norms) / qn
    sims = np.where(norms == 0, -1.0, sims)
    order = np.lexsort((np.arange(len(sims)), -sims))[:k]  # ties -> lower index
    return [(int(i), float(sims[i])) for i in order]


# ---------------------------------------------------------------- simplified HNSW
class HNSW:
    def __init__(self, vectors, M=8, ef_construction=None, seed=42):
        self.v = np.asarray(vectors, dtype=float)
        n = np.linalg.norm(self.v, axis=1, keepdims=True)
        self.v = self.v / np.where(n == 0, 1, n)
        self.M = M
        self.M0 = 2 * M
        self.mL = 1.0 / math.log(max(M, 2))
        rng = random.Random(seed)
        N = len(self.v)
        self.level = [int(-math.log(1.0 - rng.random()) * self.mL) for _ in range(N)]
        self.graph = []  # graph[layer] = {node: [neighbours]}
        self.entry = None
        self.top = -1
        for i in range(N):
            self._insert(i)

    def _sim(self, q, i):
        return float(self.v[i] @ q)

    def _insert(self, i):
        lvl = self.level[i]
        while len(self.graph) <= lvl:
            self.graph.append({})
        for l in range(lvl + 1):
            self.graph[l][i] = []
        if self.entry is None:
            self.entry, self.top = i, lvl
            return
        q = self.v[i]
        ep = self.entry
        for l in range(self.top, lvl, -1):  # greedy descent above the node's level
            ep = self._greedy(q, ep, l)[0]
        for l in range(min(lvl, self.top), -1, -1):
            existing = [j for j in self.graph[l] if j != i]
            if not existing:
                continue
            sims = self.v[existing] @ q  # exhaustive neighbour selection (allowed)
            top = np.argsort(-sims, kind="stable")[: self.M]
            cap = self.M0 if l == 0 else self.M
            for t in top:
                j = existing[int(t)]
                self.graph[l][i].append(j)
                self.graph[l][j].append(i)
                if len(self.graph[l][j]) > cap:  # keep the closest `cap` links
                    nb = self.graph[l][j]
                    s = self.v[nb] @ self.v[j]
                    keep = np.argsort(-s, kind="stable")[:cap]
                    self.graph[l][j] = [nb[int(x)] for x in keep]
        if lvl > self.top:
            self.entry, self.top = i, lvl

    def _greedy(self, q, ep, layer):
        cur, cs = ep, self._sim(q, ep)
        moved = True
        while moved:
            moved = False
            for nb in self.graph[layer][cur]:
                s = self._sim(q, nb)
                if s > cs:
                    cur, cs, moved = nb, s, True
        return cur, cs

    def search(self, query, k=10, ef=50, trace=None):
        if self.entry is None:
            return []
        q = np.asarray(query, dtype=float)
        n = np.linalg.norm(q)
        if n == 0:
            return []
        q = q / n
        ef = max(ef, k)
        ep = self.entry
        if trace is not None:
            trace.append(f"entry point = node {ep} (top layer {self.top})")
        for l in range(self.top, 0, -1):
            new, s = self._greedy(q, ep, l)
            if trace is not None:
                trace.append(f"layer {l}: greedy walk {ep} -> {new} (cos={s:.4f})")
            ep = new
        visited = {ep}
        s0 = self._sim(q, ep)
        cand = [(-s0, ep)]      # max-heap on similarity (priority queue)
        best = [(s0, ep)]       # min-heap holding the ef best
        while cand:
            ns, c = heapq.heappop(cand)
            if -ns < best[0][0] and len(best) >= ef:
                break
            for nb in self.graph[0][c]:
                if nb in visited:
                    continue
                visited.add(nb)
                s = self._sim(q, nb)
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(cand, (-s, nb))
                    heapq.heappush(best, (s, nb))
                    if len(best) > ef:
                        heapq.heappop(best)
        res = sorted(best, key=lambda t: (-t[0], t[1]))[:k]
        if trace is not None:
            trace.append(f"layer 0: ef={ef}, visited {len(visited)} nodes")
            trace.append("final candidates: " + ", ".join(str(i) for _, i in res))
        return [(i, float(s)) for s, i in res]


# ---------------------------------------------------------------- RAG
INSUFFICIENT = "INSUFFICIENT EVIDENCE: the course guides do not contain enough support to answer this question."


class KnowledgeLens:
    def __init__(self, docs_dir, chunk_size=100, overlap=20, method="exact", M=8, seed=42):
        self.chunks = load_chunks(docs_dir, chunk_size, overlap)
        self.emb = TfidfEmbedder().fit([c.heading + " " + c.text for c in self.chunks])
        self.vectors = self.emb.embed_many([c.heading + " " + c.text for c in self.chunks])
        self.hnsw = HNSW(self.vectors, M=M, seed=seed) if method == "hnsw" else None
        self.M, self.seed = M, seed

    def _hnsw(self):
        if self.hnsw is None:
            self.hnsw = HNSW(self.vectors, M=self.M, seed=self.seed)
        return self.hnsw

    def retrieve(self, question, k=3, method="exact", ef=50):
        q = self.emb.embed(question)
        if not q.any():
            return []
        hits = exact_knn(self.vectors, q, k) if method == "exact" else self._hnsw().search(q, k, ef)
        return [{"chunk": self.chunks[i], "score": s} for i, s in hits]

    @staticmethod
    def build_prompt(question, hits):
        ctx = "\n".join(f"[{n}] ({h['chunk'].source} | {h['chunk'].id}) {h['chunk'].text}"
                        for n, h in enumerate(hits, 1))
        return ("Answer the question using ONLY the numbered evidence below. "
                "Cite the passages you use like [1]. If the evidence is not enough, say so.\n\n"
                f"Evidence:\n{ctx}\n\nQuestion: {question}\nAnswer:")

    def coverage(self, question, chunk):
        """Share of the question's content terms (idf weighted) that occur in the chunk."""
        qt = set(tokenize(question)) & set(self.emb.vocab)
        allq = set(tokenize(question))
        if not allq:
            return 0.0
        ct = set(tokenize(chunk.heading + " " + chunk.text))
        # a term unseen in the guides is maximally rare, so it gets the largest idf
        top_idf = float(self.emb.idf.max())
        w = lambda t: self.emb.idf[self.emb.vocab[t]] if t in self.emb.vocab else top_idf
        tot = sum(w(t) for t in allq)
        return sum(w(t) for t in qt & ct) / tot if tot else 0.0

    def extractive_answer(self, question, hits, max_sentences=3):
        qt = set(tokenize(question))
        scored = []
        for n, h in enumerate(hits, 1):
            for s in re.split(r"(?<=[.!?])\s+|\n+", h["chunk"].text):
                s = s.strip().lstrip("-*0123456789. ").replace("**", "").replace("`", "")
                if not s or s[0] in "|#" or s.startswith("---"):
                    continue  # skip table rows, headings and rules
                st = set(tokenize(s))
                if len(st) < 3:
                    continue
                ov = len(qt & st)
                if ov:
                    scored.append((ov / math.sqrt(len(st)), -n, s.strip(), n))
        scored.sort(reverse=True)
        picked = scored[:max_sentences]
        return " ".join(f"{s} [{n}]" for _, _, s, n in picked)

    def answer(self, question, k=3, method="exact", ef=50, min_sim=0.15, min_cov=0.3, max_unseen=1):
        """Evidence rule (all three must hold, so a similarity threshold alone is never proof):
        1. top cosine >= min_sim, 2. the best chunk covers >= min_cov of the question's idf-weighted
        terms, 3. at most max_unseen question terms are completely absent from the guides
        (catches unsupported premises such as an invented 'Raft' protocol)."""
        hits = self.retrieve(question, k, method, ef)
        out = {"question": question, "method": method, "k": k, "hits": hits,
               "prompt": self.build_prompt(question, hits) if hits else "", "answer": INSUFFICIENT,
               "citations": [], "abstained": True, "reason": ""}
        if not hits:
            out["reason"] = "no usable embedding or nothing retrieved"
            return out
        top = hits[0]
        cov = max(self.coverage(question, h["chunk"]) for h in hits)
        out["top_score"], out["coverage"] = top["score"], cov
        unseen = sorted(t for t in set(tokenize(question)) if t not in self.emb.vocab)
        if len(unseen) > max_unseen:
            out["reason"] = f"{len(unseen)} question terms never appear in the guides: {unseen}"
            return out
        if top["score"] < min_sim:
            out["reason"] = f"top similarity {top['score']:.3f} < min_sim {min_sim}"
            return out
        if cov < min_cov:
            out["reason"] = f"term coverage {cov:.2f} < min_cov {min_cov}"
            return out
        ans = self.extractive_answer(question, hits)
        if not ans:
            out["reason"] = "no sentence in retrieved passages overlaps the question"
            return out
        nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", ans)})
        out["answer"] = ans
        out["citations"] = [{"ref": n, "id": hits[n - 1]["chunk"].id, "source": hits[n - 1]["chunk"].source}
                            for n in nums]
        out["abstained"] = False
        out["reason"] = "evidence rule passed"
        return out


def format_result(res, diagnostic=False):
    lines = []
    if diagnostic:
        lines.append(f"== method={res['method']} k={res['k']}")
        lines.append("== RETRIEVAL")
        for n, h in enumerate(res["hits"], 1):
            c = h["chunk"]
            lines.append(f"  [{n}] {c.id} score={h['score']:.4f} heading='{c.heading}'\n      {c.text[:160]}...")
        if "top_score" in res:
            lines.append(f"== EVIDENCE RULE: top={res['top_score']:.3f} coverage={res['coverage']:.2f} -> {res['reason']}")
        else:
            lines.append(f"== EVIDENCE RULE: {res['reason']}")
        lines.append("== PROMPT\n" + res["prompt"])
        lines.append("== ANSWER")
    lines.append(res["answer"])
    if res["citations"]:
        lines.append("Sources:")
        for c in res["citations"]:
            lines.append(f"  [{c['ref']}] {c['source']} ({c['id']})")
    return "\n".join(lines)
