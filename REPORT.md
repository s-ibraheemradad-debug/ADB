# Lab 09 Report - KnowledgeLens

Ibrahim Atef, 202301058. All numbers below were produced by the submitted code
(`python benchmark.py`, `python evaluate_rag.py`) on the guides in `data/guides/`.

## 1. Design choices
- **Documents.** The 19 Markdown files under `labs/lab02` to `labs/lab08` of the course repo (284 chunks at 100 words / 20 overlap).
- **Chunking.** Word windows with configurable size and overlap. Each chunk has a unique id `path#n`, its source path, the nearest preceding heading and its text. Empty chunks are never created (tested). Line breaks are kept inside the chunk so sentences can be split later.
- **Embeddings.** One TF-IDF model (sublinear tf, smoothed idf, light suffix stemming, stop words removed, L2 normalised) embeds both chunks (heading + text) and queries. I chose TF-IDF because it needs no downloaded weights and keeps the project NumPy only. A query with no known term gives a zero vector, which counts as "no usable embedding".
- **Exact search.** Cosine similarity against every vector with NumPy, ties broken by lower index.
- **HNSW.** Levels are drawn with `floor(-ln(u) * 1/ln(M))` from a seeded RNG. Each node is linked to its M nearest nodes in each of its layers, chosen exhaustively (allowed by the sheet); layer 0 allows 2M links, and an over-full neighbour list keeps its closest links. Entry point is the highest-level node. Query: greedy walk down the upper layers, then at layer 0 a best-first search with a visited set, a max-heap of candidates and a min-heap of the `ef` best. `M` and `ef` are parameters. All vectors live at layer 0 (tested).
- **Prompt.** Numbered context `[n] (path | chunk id) text`, the question, and the instruction to answer only from the evidence and cite `[n]`. `--debug-prompt` prints it.
- **Answer generation.** Offline and extractive: it takes the sentences from the retrieved chunks that share the most question terms and tags each with the chunk number. Citations are produced only from retrieved chunks, so they cannot invent ids (tested).
- **Evidence rule.** Abstain unless all of these hold: (1) top cosine >= `min_sim` (0.15); (2) the best chunk covers >= `min_cov` (0.30) of the question's idf-weighted terms, where terms unseen in the guides count with the highest idf; (3) at most `max_unseen` (1) question terms are absent from the whole collection. Rule 3 is a heuristic aimed at unsupported premises. The defaults were set after seeing the five questions, so they are not a tuned-on-held-out result.
- **Diagnostics.** `--diagnostic` shows the method, ranked chunks with scores, the evidence-rule decision, the prompt, the answer and the sources, so a failure can be placed in retrieval or in generation.

## 2. Vector search experiment
2000 random normalised vectors, 64 dimensions, 10 random queries, seed 42, k = 10, M = 8.

```
N=2000 dim=64 queries=10 k=10 M=8 seed=42 (HNSW build 0.52s, top layer 4)
setting       recall@10   mean ms/query
exact             1.000           0.369
hnsw ef=10        0.310           0.335
hnsw ef=50        0.770           0.952

HNSW trace for query 0 (ef=50):
  entry point = node 520 (top layer 4)
  layer 4: greedy walk 520 -> 520 (cos=-0.0807)
  layer 3: greedy walk 520 -> 725 (cos=0.0512)
  layer 2: greedy walk 725 -> 1455 (cos=0.1348)
  layer 1: greedy walk 1455 -> 1455 (cos=0.1348)
  layer 0: ef=50, visited 568 nodes
  final candidates: 591, 231, 543, 1350, 243, 888, 1275, 1046, 1303, 1741
  final (id, cosine): [(591, 0.3877), (231, 0.3728), (543, 0.3565), (1350, 0.3554), (243, 0.3461), (888, 0.3393), (1275, 0.3265), (1046, 0.3141), (1303, 0.3115), (1741, 0.3046)]
```

Mean recall@10 is measured against exact search. Query time varies a little between runs; recall does not.

**Trade-off.** With ef = 10 the search explores few nodes and only 31% of the true top 10 are found. ef = 50 explores more of the layer-0 graph and recall rises to 77%, at about 3x the time. In this run HNSW is not faster than exact search: at N = 2000 a single NumPy matrix product is very cheap, while my HNSW is pure Python and visits hundreds of nodes. Random Gaussian vectors in 64 dimensions are also a hard case (all points are almost equally far apart), so recall is lower than it would be on clustered real embeddings. The speed advantage of HNSW would appear at much larger N.

**HNSW trace** is printed at the end of the benchmark (query 0, ef = 50): entry point, one line per layer transition, number of layer-0 nodes visited and the final candidate ids (see the block above).

## 3. RAG evaluation
Questions and expected sources are in `rag_questions.json` (written before the first run; afterwards I only added `"k": 5` for Q3 so both sources fit in the context, and tuned the evidence rule as described in section 1). Output of `evaluate_rag.py`:

```
## Five questions (chunk 100/20, method=exact, k=3, 284 chunks)

Q1 [direct factual] What does the redo phase of ARIES replay, and when is a log record skipped?
  expected: ['labs/lab08/README.md']
  retrieved: labs/lab08/README.md#16 (0.249); labs/lab08/README.md#7 (0.213); labs/lab08/README.md#38 (0.180)
  evidence rule: top=0.249 coverage=0.58 -> evidence rule passed
  answer: A record is skipped when any of these holds: [1] described by a log record. [2] In aries.py the LSN is the record's position in the log, starting at 1. [2]
  citations: [1] labs/lab08/README.md#16, [2] labs/lab08/README.md#7
  check: expected sources retrieved; answer cites expected source

Q2 [paraphrased] After a crash, how does recovery re-apply logged changes so the database returns to its exact pre-crash state?
  expected: ['labs/lab08/README.md']
  retrieved: labs/lab08/README.md#0 (0.219); labs/lab08/README.md#16 (0.191); labs/lab08/README.md#25 (0.173)
  evidence rule: top=0.219 coverage=0.39 -> evidence rule passed
  answer: losers alike, so that the database reaches the exact state it had at the crash. [2] Week 8 covers crash recovery. [1] its page is not in the DPT (the page was clean at the crash), [2]
  citations: [1] labs/lab08/README.md#0, [2] labs/lab08/README.md#16
  check: expected sources retrieved; answer cites expected source

Q3 [two passages] Which index suits write-heavy systems, and how does MVCC let readers see a consistent snapshot while writers keep working?
  expected: ['labs/lab04/README.md', 'labs/lab07/README.md']
  retrieved: labs/lab07/README.md#3 (0.191); labs/lab07/README.md#4 (0.152); labs/lab07/README.md#6 (0.143); labs/lab04/README.md#23 (0.143); labs/lab07/README.md#0 (0.140)
  evidence rule: top=0.191 coverage=0.37 -> evidence rule passed
  answer: If A reads again, should it see [1] to read 100 because its snapshot is still 0. [3] read, and why a transaction sees its own writes. [5]
  citations: [1] labs/lab07/README.md#3, [3] labs/lab07/README.md#6, [5] labs/lab07/README.md#0
  check: expected sources retrieved; answer cites expected source

Q4 [unrelated] What is a good recipe for chocolate cake?
  expected: unsupported
  retrieved: labs/lab04/README.md#24 (0.156); labs/lab08/disaster_recovery_plan.md#8 (0.147); labs/lab08/disaster_recovery_plan.md#20 (0.142)
  evidence rule: top=0.156 coverage=0.22 -> 3 question terms never appear in the guides: ['cake', 'chocolate', 'recipe']
  answer: INSUFFICIENT EVIDENCE: the course guides do not contain enough support to answer this question.
  citations: none
  check: correct abstention

Q5 [misleading (unsupported premise)] Why does the Lab 4 B+ tree use the Raft consensus protocol to replicate its nodes?
  expected: unsupported
  retrieved: labs/lab04/README.md#21 (0.260); labs/lab08/disaster_recovery_plan.md#2 (0.168); labs/lab08/disaster_recovery_plan.md#7 (0.152)
  evidence rule: top=0.260 coverage=0.46 -> 2 question terms never appear in the guides: ['raft', 'replicate']
  answer: INSUFFICIENT EVIDENCE: the course guides do not contain enough support to answer this question.
  citations: none
  check: correct abstention

## Comparison on Q1: k = 2 vs 5, chunking 100/20 vs 200/40 (exact search, TF-IDF)

chunking  k   retrieved sources (rank order)                                        abstained
100/20    2   lab08/README.md#16, lab08/README.md#7                                 False
           answer: A record is skipped when any of these holds: [1] described by a log record. [2] In aries.py the LSN is the record's position in the log, starting at 1. [2]
100/20    5   lab08/README.md#16, lab08/README.md#7, lab08/README.md#38, practice/WORKSHEET.md#2, lab08/README.md#1False
           answer: A record is skipped when any of these holds: [1] described by a log record. [2] In aries.py the LSN is the record's position in the log, starting at 1. [2]
200/40    2   lab08/README.md#8, lab08/README.md#7                                  False
           answer: Redo writes no log records. [1] A record is skipped when any of these holds: [1] Redo: repeat history [1]
200/40    5   lab08/README.md#8, lab08/README.md#7, lab08/README.md#3, lab08/README.md#19, lab08/README.md#0False
           answer: Redo writes no log records. [1] A record is skipped when any of these holds: [1] In aries.py the LSN is the record's position in the log, starting at 1. [3]
```

### Evidence check (my reading of each answer against the source text)
| Q | Retrieval | Answer vs source |
|---|---|---|
| Q1 direct | Redo section of `lab08/README.md` is rank 1 | **Partly supported.** Every sentence is copied from the retrieved chunks, but the answer is incomplete (it starts the "skipped when" list without the three conditions) and one sentence, about LSN numbering, is off topic. |
| Q2 paraphrase | `lab08/README.md` at ranks 1 to 3 | **Partly supported.** One sentence ("so that the database reaches the exact state it had at the crash") is the right redo statement; the other two are loosely related. |
| Q3 two passages | Four `lab07` chunks and one `lab04` chunk (the LSM/write-heavy passage, rank 4) | **Not supported as an answer.** Retrieval found both sources, but the answer uses only `lab07` sentences and says nothing about the LSM tree (see failure below). |
| Q4 unrelated | Weak matches only | Correct abstention (3 unseen terms: cake, chocolate, recipe). |
| Q5 misleading | `lab04/README.md#21` (concurrency section) at rank 1 | Correct abstention (unseen terms: raft, replicate). Without rule 3 this question passed rules 1 and 2 (top cosine 0.26, coverage 0.46) and was answered with unrelated sentences. |

### k and chunk-size comparison (question Q1)
See the second table printed above. Findings from this run:
- **k = 2 vs 5 (100/20).** The top two chunks are the same; k = 5 adds three less relevant chunks (a worksheet chunk among them) to the prompt. The extractive answer did not change, so a larger k only added noise here.
- **100/20 vs 200/40.** With 200-word chunks the redo section lands in one chunk (`lab08/README.md#8`) and the answer begins with "Redo writes no log records. A record is skipped when any of these holds", which is closer to the question than the 100-word answer. Larger chunks keep a section together but add unrelated text to the prompt.

### Failure and limitation
**Q3 is a generation failure, not a retrieval failure.** The retrieval table shows `labs/lab04/README.md#23` at rank 4, so the LSM passage was available. The extractive answerer ranks sentences by shared question words and the many `lab07` sentences about snapshots and readers win, so the answer never mentions the write-heavy index. A real language model could combine both passages; the offline extractive method cannot.
Other limitations: TF-IDF only matches words, so a paraphrase with no shared vocabulary would miss (Q2 worked because "recovery", "crash" and "state" are shared); rule 3 can wrongly abstain on a question with two legitimate new words; the answers are copied sentences, not written prose; the HNSW build is quadratic because neighbour selection is exhaustive.

## 4. Tests
`python test_search.py` runs 7 tests: exact ranking, HNSW results (layer 0 holds every vector, distinct results, recall floor, fixed-seed levels), chunking (overlap, no empty chunks, unique ids, headings), citation validity, RAG abstention, prompt content, and the HNSW method inside the RAG pipeline.
