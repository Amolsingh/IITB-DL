# RAG Project Submission Pack — Offline Wikipedia Hybrid RAG

Team: Anirban Bhaduri · Anubhav Anjan · Ashutosh Chittora · Amol Singh

> **How to use this document.** Sections 1–4 are finished written deliverables. Sections 5–6 contain the experimental plan and a results template. Every cell marked **⟦FILL⟧** must be filled from `summary.md` produced by `06_controlled_ablations.py` on your machine — do not type a number that the script did not produce. Everything already measured (the saved 500-question run) is quoted exactly as it appears in notebook 05.

---

## 1. Analysis of three research papers

Each paper is analysed on the six aspects required by the brief: (a) motivation and problem, (b) methodology and architecture, (c) technical components and algorithms, (d) datasets and metrics, (e) results and limitations, (f) what we adopt or improve.

### 1.1 Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020)

**(a) Motivation.** Large pre-trained language models store facts in their weights. That knowledge is hard to inspect, hard to update without retraining, and the model can produce plausible but unsupported statements (hallucination). Earlier retrieval-based models (e.g. REALM, ORQA) were mostly extractive; earlier generators had no explicit access to external text. RAG asks: can we combine a *parametric* memory (the seq2seq model) with a *non-parametric* memory (a retrievable text index) and train them end to end?

**(b) Architecture.** Two components: a retriever pη(z|x) and a generator pθ(y|x,z). The retriever is a DPR bi-encoder over a Wikipedia index; the generator is BART-large. Given question x, retrieve top-K passages z, then generate answer y conditioned on x and each z.

**(c) Algorithms.** Two ways of marginalising over the latent passage z:

- **RAG-Sequence:** the *same* passage is used for the whole answer; p(y|x) ≈ Σ_{z∈top-K} pη(z|x) · Π_i pθ(y_i | x, z, y_<i).
- **RAG-Token:** a *different* passage may be used for each generated token; p(y|x) ≈ Π_i Σ_z pη(z|x) · pθ(y_i | x, z, y_<i).

The document encoder is kept fixed (so the index need not be rebuilt); the query encoder and generator are fine-tuned jointly with the negative marginal log-likelihood. Maximum-inner-product search uses FAISS with an HNSW index. Decoding needs special handling ("thorough" vs "fast" decoding for RAG-Sequence) because the marginal is not a simple beam search.

**(d) Data and metrics.** Wikipedia split into 100-word passages (~21M). Tasks: Natural Questions, TriviaQA, WebQuestions and CuratedTREC (exact match), MS-MARCO NLG, Jeopardy question generation (BLEU / human judgement of factuality and specificity) and FEVER (label accuracy).

**(e) Results and limitations.** State-of-the-art open-domain QA at the time (RAG-Sequence 44.5 EM on NQ), and generations judged more factual and specific than BART alone. Limitations: heavy training cost; retrieval collapse on some tasks (e.g. story generation); knowledge is only as current as the index; the generator can still ignore or misuse the retrieved text, and the paper does not guarantee faithfulness.

**(f) Adopt / improve.** *Adopt:* conditioning generation on retrieved Wikipedia passages, and the separation of retriever and generator. *Differ:* we do **not** train jointly; our retriever and generator are frozen pre-trained models, so our "RAG" is closer to *retrieve-then-read* than to the paper's end-to-end model. *Our additions:* hybrid dense+BM25 retrieval, cross-encoder evidence selection, and an auditable prompt trace. *Comparison caveat:* our EM numbers cannot be compared directly with 44.5 — different corpus (Nov-2023, 8 of 41 shards), different generator (Flan-T5-small, 77M parameters vs BART-large) and no fine-tuning.

### 1.2 Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (EMNLP 2020)

**(a) Motivation.** Sparse retrieval (TF-IDF/BM25) matches exact terms and fails when the question paraphrases the passage ("vocabulary mismatch"). Earlier dense retrievers needed expensive pre-training (ORQA's inverse-cloze task). Can a strong dense retriever be learned from a modest number of question–answer pairs alone?

**(b) Architecture.** A *dual encoder*: one BERT-base encoder for questions E_Q, one for passages E_P; relevance = dot product sim(q,p) = E_Q(q)ᵀ E_P(p). All passage vectors are pre-computed offline and indexed with FAISS; at query time only the question is encoded.

**(c) Algorithms.** Training objective: negative log-likelihood of the positive passage against negatives, L = −log( e^{sim(q,p⁺)} / (e^{sim(q,p⁺)} + Σ_j e^{sim(q,p_j⁻)}) ). The key ablation is the *choice of negatives*: random, BM25-retrieved hard negatives, and **in-batch negatives** (reusing other examples' positives as negatives — a very cheap way to get B−1 negatives per question). The best recipe was in-batch negatives plus one BM25 hard negative per question.

**(d) Data and metrics.** Natural Questions, TriviaQA, WebQuestions, CuratedTREC and SQuAD; passages are 100-word Wikipedia blocks. Metric: **top-k retrieval accuracy** — the fraction of questions where at least one of the top-k passages *contains the answer string* — followed by end-to-end EM with a reader.

**(e) Results and limitations.** On NQ, top-20 accuracy 78.4% for DPR (single-dataset training) versus 59.1% for BM25; dense retrieval helped most on entity-light, paraphrased questions. DPR was *worse* than BM25 on SQuAD, because SQuAD annotators wrote questions while looking at the passage (high lexical overlap) and the passages are drawn from few articles. Limitations: needs labelled training pairs; poor out-of-domain generalisation; cannot match rare entity names reliably.

**(f) Adopt / improve.** *Adopt:* dense retrieval + precomputed index + answer-string-based retrieval accuracy as a label-light metric (we reuse this idea in our evaluation). *Differ:* we use off-the-shelf BGE-small (384-d, cosine on normalised vectors, pgvector HNSW) rather than training our own DPR. *Improve:* DPR's own SQuAD result is the motivation for **hybrid** search — our saved diagnostics reproduce the same pattern (named-article queries: BM25 Recall@50 94.9% vs dense 75.4%; curated factual: dense 97.3% vs BM25 72.0%).

### 1.3 Nogueira & Cho, *Passage Re-ranking with BERT* (arXiv 2019)

**(a) Motivation.** First-stage retrievers (BM25) are fast but rank by shallow term overlap; the best passage is often present in the top-1000 but not at the top. A model that reads query and passage *together* should rank better.

**(b) Architecture.** A two-stage pipeline: BM25 retrieves candidates; a fine-tuned **cross-encoder** BERT re-scores each (query, passage) pair and the list is re-sorted.

**(c) Algorithms.** Input `[CLS] query [SEP] passage [SEP]`, truncated to 512 tokens; the [CLS] vector feeds a single-layer classifier giving P(relevant). Trained with binary cross-entropy on relevant / non-relevant pairs. Because every candidate needs a full forward pass, cost scales linearly with the number of candidates — hence it can only be applied to a short list.

**(d) Data and metrics.** MS MARCO passage ranking (metric **MRR@10**) and TREC-CAR (metric **MAP**).

**(e) Results and limitations.** BERT-large reached 0.358 MRR@10 on the MS MARCO evaluation set and 0.335 MAP on TREC-CAR — large gains over earlier neural rankers. Limitations: latency (a forward pass per candidate), 512-token truncation, and a ceiling set by first-stage recall — a reranker cannot recover a passage the retriever never returned.

**(f) Adopt / improve.** *Adopt:* retrieve-then-rerank. *Differ:* we use the small distilled `ms-marco-MiniLM-L6-v2` cross-encoder on CPU. *Our improvement (to be tested, not assumed):* we score **sentence-level windows** inside candidate chunks, so the evidence that is packed into Flan-T5's 512-token budget is the most relevant sentences rather than whole 220-token chunks. Ablations `hybrid_chunk_rerank` vs `hybrid_focused_nolead` isolate exactly this idea.

### 1.4 Supplementary papers that justify specific components

| Paper | What it justifies in our system |
|---|---|
| Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (SIGIR 2009) | RRF score Σ 1/(k+rank) with k = 60: fuses BM25 and cosine rankings without normalising incomparable scores |
| Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009) | BM25: IDF, term-frequency saturation, length normalisation |
| Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using HNSW graphs* (TPAMI 2018) | The pgvector HNSW index: m, ef_construction, ef_search trade recall against latency |
| Xiao et al., *C-Pack: Packaged Resources to Advance General Chinese Embedding* (2023) | BGE embedding family; query-instruction prefix for retrieval |
| Chung et al., *Scaling Instruction-Finetuned Language Models* (2022) | Flan-T5 family: instruction-tuned generators suited to short extractive-style QA |
| Izacard & Grave, *Leveraging Passage Retrieval with Generative Models for Open Domain QA* (FiD, EACL 2021) | Motivation for our "generate-from-evidence" answer-fusion variant (note: ours is *not* a faithful FiD reproduction) |

---

## 2. Dataset selection and justification

### 2.1 Knowledge corpus: `wikimedia/wikipedia`, snapshot `20231101.en`

| Property | Value |
|---|---|
| Source | Hugging Face `wikimedia/wikipedia`, pinned revision `b04c8d1c…` |
| Content | Cleaned plain text of English Wikipedia articles (id, url, title, text) |
| Size | 41 Parquet shards, 11.63 GB compressed; we download all 41 |
| Indexed subset | Shards 00000–00007: **1,250,310 articles → 5,665,798 passages** |
| Chunking | ≤220 body tokens + ≤28 title tokens, 32-token overlap, sentence-aware |

**Why it is appropriate.** (1) Wikipedia is the standard corpus of open-domain QA — NQ, TriviaQA, DPR and RAG all retrieve from it, so our setup is directly comparable in kind. (2) It is large enough (millions of passages) that approximate search, hybrid fusion and latency are real engineering problems rather than toy ones. (3) It is freely licensed and can be stored locally, which makes a genuinely offline system possible. **Known limitations:** a November-2023 snapshot (static), and we index about one fifth of it (8 of 41 shards), so some questions have no supporting article. We therefore report an *answer-in-evidence ceiling* alongside accuracy (Section 5).

### 2.2 Evaluation datasets considered

| Dataset | What it is | Why use / not use it here |
|---|---|---|
| **Natural Questions (NQ-open)** | Real Google search queries answered from Wikipedia; short answers. Open-domain splits ≈79k train / 8.8k dev / 3.6k test | **Chosen as our independent held-out test.** Questions were written by users who never saw our passages — no lexical leakage. Answer-string matching works without passage labels. |
| TriviaQA | Trivia questions with evidence documents; ≈95k QA pairs | **Chosen as optional second test** (entity-heavy, favours BM25) — a good stress test for hybrid search. |
| HotpotQA | 113k multi-hop questions needing two articles | Out of scope: our pipeline does single-pass retrieval; reported as future work and a known failure type. |
| SQuAD | Crowd-written questions written *while reading* the passage | Rejected as headline benchmark: high lexical overlap inflates BM25 (DPR paper's own caveat). |
| MS MARCO | Bing queries over web passages | Rejected as QA test (web corpus, not Wikipedia); relevant only because our cross-encoder was trained on it. |
| BEIR / KILT | Multi-dataset retrieval / knowledge-intensive suites | Too heavy for our compute; cited as the proper way to evaluate generalisation in future work. |
| Our own banks | 150 curated factual questions; 350 sampled lookups (named-article and verbatim-description) | **Kept as in-domain diagnostics only.** They were built from passages in our own index, and some were used while fixing the evidence selector, so they are *development* data, not an unbiased test. |

**Protocol.** Development set = the 150 curated questions (all tuning happens here). Frozen test sets = 500 NQ-open dev questions sampled with seed 42 (and optionally 500 TriviaQA). The SHA-256 of each question file and the sampling seed are written to `manifest.json` *before* any condition is run.

---

## 3. Theory of RAG components (with how each choice is made in our system)

| Component | What it does and why it is needed | Our configuration |
|---|---|---|
| **Ingestion & preprocessing** | Read raw articles, keep id/title/url, record character offsets so any passage can be traced back to source. Without provenance, answers cannot be audited. | Parquet → articles; passage id = `article_id:start:end`; resumable batches with checkpoints committed in the same transaction |
| **Chunking** | Embedding models and LLMs have token limits, and one vector for a whole article blurs many topics. Small chunks are precise but lose context; large chunks keep context but dilute the embedding. Overlap prevents a fact from being cut in half. | 220 body tokens, 32 overlap, sentence-aware; title prepended to the embedding input; total ≤256 tokens |
| **Embedding model** | Maps text to a vector such that semantically similar texts are close. Queries and passages must use the *same* model; BGE additionally needs a query instruction prefix. | BGE-small-en-v1.5, 384-d, L2-normalised (cosine = dot product), stored as `halfvec` (16-bit) |
| **Vector DB & index** | Exact search over 5.7M vectors is O(N·d) per query. HNSW builds a layered proximity graph: sparse upper layers route greedily, dense bottom layer refines — roughly logarithmic search, at the cost of approximation and memory. | PostgreSQL + pgvector; m=16, ef_construction=128 (build), ef_search=200 (query): larger → higher recall, slower |
| **Dense retrieval** | Finds passages by meaning, robust to paraphrase; weak on rare names, numbers and codes. | Top-50 by cosine distance |
| **BM25** | Scores a passage by Σ over query terms of IDF × saturated, length-normalised term frequency. Strong on exact names and rare terms; blind to synonyms. | SQLite FTS5 BM25, title weight 2, body weight 1, top-50, 3-s timeout |
| **Hybrid search / RRF** | Cosine and BM25 scores live on different scales, so we fuse **ranks**: score(d) = Σ 1/(60 + rank). Passages ranked well by both branches float up; one branch's failure is covered by the other. | RRF over both lists, keep 30 + introductory passage of up to 10 matched articles |
| **Similarity search & Top-K** | K trades recall against context budget and distraction: more passages raise the chance the answer is present but dilute the prompt and, for a small model, can reduce accuracy. | Candidate pools 50/50 → 30 → final K ∈ {1,3,5}, default 3 |
| **Reranking** | A bi-encoder compares two independent vectors; a cross-encoder reads question and text jointly and sees interactions (negation, who-did-what-to-whom). Too slow for millions of passages, ideal for ~30. | MiniLM-L6 cross-encoder over sentence windows; ≤2 passages per article; duplicate-overlap removal |
| **Context construction & prompting** | The generator can only use what fits in its window. Order, titles, and instructions affect answers; the prompt must be auditable. | `Context: … Question: … Answer:` packed into 512 tokens; omitted/truncated passages are logged |
| **LLM generation** | Turns evidence into an answer. A small model follows evidence but cannot reason over long or conflicting context. | Flan-T5-small (beam 4, ≤160 new tokens); alternatives tested in Section 5 |
| **Query routing / external retrieval** | Decide whether to retrieve, which source, or abstain. Not implemented (offline scope); our `closed_book` condition is the measurable baseline for "do we need retrieval at all?" | Out of scope — future work |

### 3.1 Evaluation metrics — definitions and when each is valid

- **Recall@K** = (questions whose gold passage appears in the top-K) / (all questions). With one gold passage per question this equals the hit rate; with several relevant passages it is relevant-retrieved / relevant-total.
- **Precision@K** = relevant in top-K / K. With one gold passage it is capped at 1/K, which is why Precision@3 ≈ 0.27–0.31 in our table is *expected* and not a defect.
- **MRR@K** = mean of 1/rank of the first relevant result (0 if absent). Rewards putting the answer first.
- **nDCG@K** = DCG/IDCG with DCG = Σ gain_i / log₂(i+1). With binary labels and one gold passage it equals 1/log₂(rank+1). Graded labels would make it more informative.
- **Exact Match / token F1** — normalised string equality / token overlap with the best reference. Harsh on valid paraphrases.
- **Alias match** — a reference string occurs in the answer. Lenient: a long wrong answer containing the right string passes.
- **Faithfulness** = supported claims / all claims in the answer, judged against the *evidence the generator saw*. An answer can be faithful and wrong (evidence was wrong or irrelevant) or correct and unfaithful (model used memorised knowledge).
- **Answer correctness** = agreement with a verified reference, human-judged on a 0 / 0.5 / 1 scale.
- **Retrieval vs generation failure.** *Answer-in-evidence* tells us whether the generator had a chance; accuracy given answer-in-evidence isolates the generator.

### 3.2 Viva preparation — likely questions and short answers

1. **Why not just use a bigger LLM?** Facts in weights go stale and cannot be traced; retrieval gives updatable, citable knowledge and works offline with a tiny model.
2. **Why rank-fuse instead of adding scores?** Cosine is in [−1,1], BM25 is unbounded and corpus-dependent; ranks are comparable, scores are not.
3. **Why k = 60 in RRF?** It damps the influence of top ranks so that no single list dominates; Cormack et al. found it robust. We will test 10/60/100 (Section 5).
4. **Why can reranking not fix a retrieval miss?** It only reorders the candidate pool; if the gold passage is not in the 30 candidates, nothing can promote it.
5. **What does `ef_search` do?** Width of the beam explored in the HNSW graph at query time; higher → better recall, more latency.
6. **Why is Precision@3 so low?** One labelled gold passage per question, so maximum is 1/3.
7. **Why did dense beat RRF at Recall@50 on factual questions (97.3% vs 96.0%)?** BM25 contributes noisy candidates there (its Recall@50 is only 72.0%); RRF pushes some dense-only hits below rank 50. Hybrid is not free — it helps most where the two branches are complementary (descriptions, named articles).
8. **Is a source hit the same as a correct answer?** No — we measured 92% answer-in-context but 69.3% alias match on the factual set: about 23 points are lost in generation.
9. **How do you know improvements are real and not tuning to the test set?** Paired design, frozen held-out NQ-open sample, bootstrap CIs, McNemar test; the 150-question bank is declared development data.
10. **What would you do with more compute?** Larger generator, fine-tune the embedder on in-domain pairs, index all 41 shards, add a query router and calibrated abstention.

---

## 4. Proposed architecture and implementation plan

**Phase A — offline preparation (done).** Download 41 shards → embed shards 0–7 (BGE) → PostgreSQL `chunks` table + HNSW index → SQLite FTS5 BM25 index with identical row ids.

**Phase B — query path (done).** Embed question → dense top-50 ‖ BM25 top-50 (parallel, BM25 timeout 3 s with vector-only fallback) → RRF → top-30 + article leads → cross-encoder over sentence windows → K evidence passages → pack 512 tokens → Flan-T5-small → answer + sources + prompt trace.

**Phase C — evaluation (this submission).** `06_controlled_ablations.py` runs ten conditions on a shared candidate pool; Section 5 specifies hypotheses, metrics, statistics and the human review.

**Design decision on the generator.** The brief says not to force Flan-T5-small. We kept it deliberately because the project must run on CPU, offline, on a laptop; it is a *constraint choice*, not a requirement. We test the choice instead of assuming it: Section 5, experiment E8, swaps in a larger Flan-T5 on the same frozen pool.

---

## 5. Individual contributions and evaluation methodology

### 5.1 What we implemented ourselves vs reused

| Reused (not claimed) | Implemented by us |
|---|---|
| BGE, MiniLM cross-encoder, Flan-T5, pgvector/HNSW, SQLite FTS5, RRF formula | Resumable ingestion with transactional checkpoints; ID-aligned dual-store (Postgres + FTS5); BM25 timeout/fallback; article-lead expansion; sentence-window evidence selection with offsets; prompt packing with omission/truncation logging; answer-fusion variant; evaluation harness with paired statistics; human-review protocol |

### 5.2 Pre-registered hypotheses (written *before* running)

| # | Hypothesis | Conditions compared | Owner |
|---|---|---|---|
| E1 | Retrieval helps a small generator | `full_k3` vs `closed_book` | Amol |
| E2 | Hybrid ≥ best single branch, but not uniformly across question types | `hybrid_no_rerank` vs `vector_only`, `bm25_only` (per group) | Anubhav |
| E3 | Cross-encoder reranking improves answer accuracy | `hybrid_chunk_rerank` vs `hybrid_no_rerank` | Ashutosh |
| E4 | Sentence-window focusing beats whole-chunk reranking under a 512-token budget | `hybrid_focused_nolead` vs `hybrid_chunk_rerank` | Ashutosh |
| E5 | Article-lead expansion recovers definitional facts | `full_k3` vs `hybrid_focused_nolead` | Ashutosh |
| E6 | K = 3 is the best trade-off; K = 5 adds distraction for a 77M-parameter model | `full_k1`, `full_k3`, `full_k5` | Ashutosh |
| E7 | Generate-from-evidence is not better than concatenation for a small model | `full_gfe_k3` vs `full_k3` | Amol |
| E8 | The generator, not retrieval, is the bottleneck | failure taxonomy; rerun with a larger Flan-T5 on the same questions | Amol / Ashutosh |
| E9 | RRF constant and candidate-pool size have small effect | set `retriever.rrf_constant` ∈ {10, 60, 100} and candidates ∈ {20, 50, 100}; compare Recall@30 | Anubhav |
| E10 | Chunk size trades precision against context | rebuild a ~20k-article sub-index with 120 / 220 / 350-token chunks via notebook 04; compare Recall@K on questions whose gold article is in the sub-index | Anirban |

A hypothesis is **supported** only if the paired 95% bootstrap CI of the difference excludes 0 *and* McNemar p < 0.05. Null results are reported as such.

### 5.3 Procedure

1. Download NQ-open validation once (online step, like model download) and save as `data/nq_open_validation.jsonl` (`question`, `answer` list). Notebook 06 has a cell that does this.
2. `qs = load_questions('data/nq_open_validation.jsonl', n=500, seed=42)` — records file hash and seed.
3. `run_ablation(qs, 'results/ablation_nq_heldout')` — resumable, writes `rows.jsonl`, `summary.md`, `summary.csv`.
4. Repeat on the in-domain 500 (`docs/hybrid_rag/rag_test_questions_500.json`) and label it *diagnostic, not held-out*. Named-article questions have no reference answer and are skipped by design.
5. `failure_taxonomy('results/ablation_nq_heldout')` — splits errors into retrieval / selection / generation failures.
6. `export_review_sheet(...)`; two team members (not the question authors) independently review 100 answers *blind to the gold answer*; `score_reviews(sheetA, sheetB)` reports faithfulness, correctness and Cohen's κ.
7. For E8 set `generator = Generator(ROOT/'models/flan-t5-base', device='cpu', threads=QUERY_THREADS)` and rerun into a new output folder.

### 5.4 Metrics reported

Recall@K, MRR@K and nDCG@K where a gold passage exists; answer-in-evidence; EM, F1, alias match with Wilson 95% CIs; faithfulness and correctness from the human review with κ; abstention rate; p50/p95 latency split into retrieval and generation.

### 5.5 Comparison with existing approaches

- **Internal baselines:** closed-book, dense-only (DPR-style), BM25-only, hybrid without rerank, and the full system.
- **Published reference points (context, not a like-for-like contest):** DPR reports 78.4% top-20 retrieval accuracy vs BM25 59.1% on NQ; RAG-Sequence reports 44.5 EM on NQ. We expect lower EM because our generator is 77M parameters, un-fine-tuned, and our index covers a fifth of Wikipedia; we report our *top-20 answer-in-pool* number so the retrieval part is comparable to DPR's metric.

### 5.6 Threats to validity (state these in the viva)

- Development questions were authored from our own index, and the selector was corrected after one of them failed — hence the held-out set.
- NQ gold answers refer to older Wikipedia; our snapshot is Nov-2023 and 8/41 shards. Missing articles cap accuracy; we report the ceiling.
- Alias match can credit wrong sentences that contain the right string; human review corrects this on a sample.
- Single run on one machine; latency depends on OS cache state.

---

## 6. Results

### 6.1 Already measured (saved 500-question run, Hybrid, K = 3, caches disabled)

| Group | N | Expected article in context | Alias match | Exact match | Token F1 |
|---|---|---|---|---|---|
| Curated factual | 150 | 137 | 104 (69.3%) | 59.3% | 0.703 |
| Description lookup | 175 | 148 | 93 (53.1%) | 51.4% | 0.677 |
| Named article | 175 | 166 | not scored | n/a | n/a |

Exact gold passage in context: 431/500 (86.2%). Median end-to-end latency 1.61 s (p95 3.82 s); 0 errors; 26 degraded (BM25 timeout → vector-only) queries.

| Branch Recall@50 | Dense | BM25 | RRF |
|---|---|---|---|
| Curated factual | 97.3% | 72.0% | 96.0% |
| Description lookup | 84.0% | 81.7% | 96.0% |
| Named article | 75.4% | 94.9% | 98.9% |

**Interpretation.** The two branches are complementary: dense wins on paraphrased factual questions, BM25 on named articles, and fusion is best (or near best) on two of three groups. On curated factual questions fusion is *not* better than dense alone — an honest negative result worth presenting. For factual questions the answer is in the context 92% of the time but matched in only 69.3%: the generator loses roughly 23 points. For description lookups the answer string is in context only 52% of the time, so retrieval/evidence selection is the bottleneck there.

### 6.2 Controlled ablation on the frozen held-out set — ⟦FILL from `summary.md`⟧

| Condition | EM | F1 | Alias [95% CI] | Answer-in-evidence | p50 ms |
|---|---|---|---|---|---|
| closed_book | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| vector_only | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| bm25_only | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| hybrid_no_rerank | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| hybrid_chunk_rerank | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| hybrid_focused_nolead | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| full_k1 / full_k3 / full_k5 | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |
| full_gfe_k3 | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ | ⟦FILL⟧ |

For each hypothesis E1–E10, write one sentence: *supported / not supported / inconclusive*, quoting Δ, its CI and McNemar p from the paired table.

### 6.3 Failure taxonomy — ⟦FILL from `failure_taxonomy`⟧

Share of errors due to retrieval, evidence selection, generation, abstention. Show **one worked example of each** with its prompt trace.

### 6.4 Human review — ⟦FILL from `score_reviews`⟧

n = 100 answers, two reviewers: faithfulness ⟦FILL⟧, correctness ⟦FILL⟧, Cohen's κ ⟦FILL⟧. State plainly that these replace the earlier AI-assisted 15-question pilot.

---

## 7. Pre-submission checklist

- [ ] Each member can explain every component in Section 3 and has run *their* experiments (Section 5.2 owners; edit the owner column to match reality).
- [ ] All ⟦FILL⟧ cells replaced with numbers from the scripts; none typed from memory.
- [ ] Held-out file hash and seed recorded before running.
- [ ] Human review done by people who did not write the questions.
- [ ] Slide deck updated: replace the "Suggested allocation" and "remaining work" slides with the completed results.
- [ ] Demo prepared: one success, one retrieval failure, one generation failure, each with its prompt trace.
