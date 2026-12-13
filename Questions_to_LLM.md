# Building an offline Wikipedia RAG system

**Prompts to an LLM, arranged in 15 sections to build the project** 


## Question index

| Questions | Topic |
|---|---|
| Q001–Q012 | [RAG fundamentals](#rag-fundamentals) |
| Q013–Q024 | [Project design and scope](#project-design-and-scope) |
| Q025–Q036 | [Wikipedia acquisition and provenance](#wikipedia-acquisition-and-provenance) |
| Q037–Q048 | [Python environment and offline models](#python-environment-and-offline-models) |
| Q049–Q060 | [Chunking and source alignment](#chunking-and-source-alignment) |
| Q061–Q072 | [PostgreSQL and pgvector](#postgresql-and-pgvector) |
| Q073–Q084 | [Embeddings and resumable ingestion](#embeddings-and-resumable-ingestion) |
| Q085–Q096 | [Dense retrieval and HNSW](#dense-retrieval-and-hnsw) |
| Q097–Q108 | [Lexical search and BM25](#lexical-search-and-bm25) |
| Q109–Q120 | [Hybrid retrieval and rank fusion](#hybrid-retrieval-and-rank-fusion) |
| Q121–Q132 | [Cross-encoder reranking](#cross-encoder-reranking) |
| Q133–Q144 | [Flan-T5 generation and attribution](#flan-t5-generation-and-attribution) |
| Q145–Q156 | [Evaluation and question design](#evaluation-and-question-design) |
| Q157–Q168 | [Controlled experiments and reproducibility](#controlled-experiments-and-reproducibility) |
| Q169–Q180 | [Debugging, demonstration and viva](#debugging,-demonstration-and-viva) |

## RAG fundamentals

**Q001.** What happens between a user asking a question and a retrieval-augmented generation (RAG) system returning an answer? Walk through one Wikipedia example.

**Q002.** How does a model’s parametric knowledge differ from the evidence it retrieves at inference time?

**Q003.** When would a Wikipedia search interface serve a user better than a RAG chatbot?

**Q004.** How would you choose between fine-tuning and retrieval for a collection that changes every month?

**Q005.** What does offline mean during data preparation, indexing and inference? Which steps still need internet access?

**Q006.** Can a generator give a correct answer from irrelevant context? Design a test that reveals this behaviour.

**Q007.** How can a model faithfully repeat a passage and still give a factually wrong answer?

**Q008.** What is the difference between retrieving the right article and retrieving the exact sentence that answers a question?

**Q009.** How do context length, retrieval depth and the number of passages in the final prompt interact?

**Q010.** Why might adding more evidence lower answer quality? Give an example involving two similar names.

**Q011.** Which questions should an offline Wikipedia system decline to answer, and what should it say?

**Q012.** Can you draw a sequence diagram for a successful query and another for a query with no supporting passage?


## Project design and scope

**Q013.** Can you turn the goal of answering questions locally from English Wikipedia into measurable acceptance criteria?

**Q014.** Which parts of this project belong in offline preparation and which must run for every question?

**Q015.** How would you divide the system into six notebooks covering acquisition, generation setup, retrieval setup, indexing, inference and experiments?

**Q016.** Can you define a Python data contract for a passage that stays consistent across retrieval, reranking and citations?

**Q017.** What should a query result contain so a reviewer can reconstruct why the system chose its answer?

**Q018.** Can you estimate disk usage for 5,665,798 vectors with 384 half-precision values each, then identify the storage costs that estimate omits?

**Q019.** How would you measure whether a laptop can handle the proposed corpus before starting a full embedding run?

**Q020.** What would a minimal end-to-end prototype look like with 100 articles and five hand-checked questions?

**Q021.** Which settings should live in configuration files, environment variables and per-query options?

**Q022.** Can you design a directory layout that separates reusable model assets, source data, indexes and experiment results?

**Q023.** What should happen if PostgreSQL is available but the lexical index is missing?

**Q024.** How would you document the difference between implementing existing methods and contributing a new research idea?


## Wikipedia acquisition and provenance

**Q025.** Why use the English Wikipedia 20231101.en snapshot for this project, and which questions become unreliable as the snapshot ages?

**Q026.** Can you write Python to list the Parquet shards at a pinned dataset revision without downloading their contents?

**Q027.** How can I verify that a manifest covers all 41 English shards and excludes other language configurations?

**Q028.** Can you implement a resumable downloader that writes partial files separately and verifies each file before publishing it?

**Q029.** How should the downloader distinguish a transient connection failure from a missing dataset revision?

**Q030.** Can you write a PyArrow example that inspects the source schema and prints three short article previews without loading a whole shard?

**Q031.** How do I preserve article IDs as text and avoid changing them during conversion between formats?

**Q032.** Can you generate a manifest for shards 00000 through 00007 and explain why those filenames correspond to the first eight shards?

**Q033.** What sampling bias might arise from indexing the first eight shards, and how could I measure it?

**Q034.** Can you write a streaming audit for missing titles, duplicate article IDs, empty bodies and malformed source URLs?

**Q035.** How would you detect an upstream file replacement when the filename stays the same?

**Q036.** What attribution and provenance information should accompany a demo built from Wikipedia excerpts?


## Python environment and offline models

**Q037.** Can you create a Python 3.11 environment specification for PyArrow, PyTorch, Transformers, Sentence Transformers, Psycopg and pgvector?

**Q038.** How do I check that Jupyter and my terminal use the same interpreter and installed package versions?

**Q039.** Can you write a preflight cell that reports free disk space, available memory and CPU thread settings?

**Q040.** How should I pin the revisions of Flan-T5-small, BGE-small-en-v1.5 and the MiniLM cross-encoder?

**Q041.** Can you write a model downloader that verifies its local file inventory and skips complete downloads?

**Q042.** How do I test that every tokenizer and model loads with local_files_only enabled after restarting the kernel?

**Q043.** Why might a notebook still contact a model hub despite having cached weights, and how can I identify the missing asset?

**Q044.** Can you implement a smoke test that embeds one sentence, scores a question–passage pair and generates one short answer?

**Q045.** How should I compare CPU and Apple Silicon acceleration for these models using the same inputs?

**Q046.** Can you diagnose an OpenMP conflict that appears when importing PyArrow and PyTorch in different orders?

**Q047.** What should I record about hardware, model revisions and library versions to reproduce latency measurements?

**Q048.** Can you write a startup check that reports missing model files clearly without automatically downloading anything?


## Chunking and source alignment

**Q049.** Why does passage size affect both retrieval precision and the amount of context the generator can use?

**Q050.** Can you write a sentence-aware chunker targeting 220 body tokens with 32 tokens of overlap?

**Q051.** How should I reserve up to 28 title tokens while respecting a 256-token encoder limit including special tokens?

**Q052.** Can you show how a fact split across two chunks becomes retrievable when the overlapping window includes the full sentence?

**Q053.** How should the chunker handle a single sentence that exceeds the entire body budget?

**Q054.** Can you implement stable passage keys using article_id, char_start and char_end?

**Q055.** How do I verify that body equals the original article slice at zero-based, end-exclusive offsets?

**Q056.** Can you write tests for Unicode punctuation, repeated sentences, blank lines and very short articles?

**Q057.** Why might 32 overlapping tokens correspond to different numbers of characters in different articles?

**Q058.** How can I detect a chunking loop that fails to advance when the overlap approaches the chunk size?

**Q059.** Can you compare fixed-token and sentence-aware chunking on a small corpus using boundary errors and retrieval recall?

**Q060.** Which stored artifacts must I rebuild after changing the chunking rules, and how can I prevent old and new chunks from mixing?


## PostgreSQL and pgvector

**Q061.** Can you explain the difference between the rag_vectors database, the rag_wiki_bge_full_v1 schema and the chunks table?

**Q062.** Can you generate SQL for chunks, metadata and checkpoints using the column types and constraints in notebook 03?

**Q063.** Why keep both a numeric primary key and a unique text chunk_id? Show how each supports a different lookup.

**Q064.** Can you write a read-only query showing three adjacent passages, their article IDs, titles, offsets and shortened body text?

**Q065.** How would you calculate the overlap between intervals [0,1167) and [976,2072), and what does it tell us about row counts?

**Q066.** Can you write SQL to count distinct articles and total passages separately and explain why the totals differ?

**Q067.** How can I inspect the installed pgvector version and verify that halfvec(384) is supported?

**Q068.** What are the memory and numerical trade-offs between vector(384) and halfvec(384)?

**Q069.** Can you write a Psycopg connection helper that respects RAG_PG_DSN, saved connection settings and PGPASSFILE without logging credentials?

**Q070.** How can I confirm that pgAdmin and a notebook are connected to the same database, role, port and schema?

**Q071.** Can you write a transaction that commits one ingestion batch and its checkpoint together, then show how a rollback affects both?

**Q072.** How do I check consistency across the three tables when there are no foreign keys linking checkpoints to passages?


## Embeddings and resumable ingestion

**Q073.** How does BGE transform an article title and passage into a 384-dimensional representation?

**Q074.** Can you write a batched embedding function that returns normalized vectors and rejects NaN or infinite values?

**Q075.** Should questions and passages use different instruction prefixes with this BGE model? How can I verify the choice against the model configuration?

**Q076.** Can you show numerically why dot product equals cosine similarity for unit-length vectors?

**Q077.** How do I stream Parquet record batches through tokenization, embedding and database writes with bounded memory?

**Q078.** Can you implement a small benchmark that varies embedding batch size and reports passages per second and peak memory?

**Q079.** How can I validate vector dimensions and norms before converting embeddings to half precision?

**Q080.** Can you write a batch writer that registers pgvector types with Psycopg and preserves passage order?

**Q081.** How should I resume after a crash between computing embeddings and committing them to PostgreSQL?

**Q082.** Can you design a fault-injection test that interrupts ingestion twice and checks for duplicate or missing passage IDs?

**Q083.** What should go into a corpus fingerprint so a changed encoder or dataset revision invalidates an old index?

**Q084.** How can I estimate completion time from recent batch throughput while accounting for unusually long articles?


## Dense retrieval and HNSW

**Q085.** How does approximate nearest-neighbour search differ from an exact scan over every passage embedding?

**Q086.** Can you illustrate how HNSW moves through sparse upper layers and explores neighbours at the base layer?

**Q087.** Can you write the SQL for a cosine HNSW index on a halfvec(384) column with m = 16 and ef_construction = 128?

**Q088.** How do m, ef_construction and ef_search affect index size, construction time and query recall?

**Q089.** Can you write a parameterized nearest-neighbour query that returns the top 50 passages and converts cosine distance into similarity?

**Q090.** How can I set ef_search = 200 for a single transaction without affecting other database sessions?

**Q091.** Can you explain how to read an EXPLAIN ANALYZE plan and determine whether PostgreSQL used the HNSW index?

**Q092.** How do I construct an exact-search baseline on a manageable subset and compare it with approximate retrieval?

**Q093.** Can you implement Recall@50 for approximate neighbours using exact top-50 IDs as the reference set?

**Q094.** Why can high nearest-neighbour recall coexist with low recall of answer-bearing evidence?

**Q095.** How should I break ties so repeated searches have a stable order when similarity scores are equal?

**Q096.** Can you design a recall-versus-latency experiment that varies ef_search while holding questions and embeddings fixed?


## Lexical search and BM25

**Q097.** How does BM25 use term frequency, inverse document frequency and document length to rank passages?

**Q098.** Can you work through a numerical BM25 example where repeating a term yields diminishing gains?

**Q099.** Why might a lexical retriever outperform dense retrieval on uncommon names, dates or chemical symbols?

**Q100.** Can you write a Python check that confirms the installed SQLite build supports FTS5?

**Q101.** How do I create a contentless FTS5 index for titles and passage bodies while keeping the original text in PostgreSQL?

**Q102.** Can you implement a streaming index builder that assigns each FTS5 rowid the matching PostgreSQL chunks.id?

**Q103.** How can I publish a completed SQLite index atomically after validating a temporary build?

**Q104.** Can you write a safe query builder that handles quotation marks, punctuation and empty input in FTS5 MATCH expressions?

**Q105.** How do AND, OR and exact-phrase searches change recall for a multiword Wikipedia question?

**Q106.** In which direction should SQLite FTS5 bm25() scores be sorted, and how can I prove it with a tiny example?

**Q107.** Can you design a test for stale row mappings where the number of SQLite entries still matches the PostgreSQL count?

**Q108.** How would you explain the difference between a term-count table and an actual BM25 score to a nontechnical audience?


## Hybrid retrieval and rank fusion

**Q109.** For the query “How do plants make food?”, can you construct two passages that lead semantic and lexical retrieval to prefer different results?

**Q110.** Why can directly adding cosine similarity and raw SQLite BM25 scores distort a hybrid ranking?

**Q111.** Can you derive reciprocal rank fusion (RRF) and explain the smoothing constant using one-based ranks?

**Q112.** What are the RRF scores for a passage ranked 2nd and 8th versus one ranked 1st in only one branch when the constant is 60?

**Q113.** Can you implement RRF in Python using passage IDs, preserving both branch ranks and treating a missing rank as zero contribution?

**Q114.** How do I merge two top-50 lists, remove duplicates and retain the best 30 candidates deterministically?

**Q115.** Can you write unit tests for completely disjoint lists, identical lists, tied scores and an empty branch?

**Q116.** How can I run SQLite search concurrently with query embedding and vector retrieval without sharing unsafe database handles?

**Q117.** Can you implement a three-second lexical timeout that records a warning and lets hybrid mode continue with dense results?

**Q118.** How should lexical-only mode behave when the same timeout occurs?

**Q119.** Can you write a query that fetches the first stored passage from up to ten matched articles and avoids adding duplicate passage IDs?

**Q120.** How do I measure whether adding article leads recovers missing answers or simply increases reranking cost?


## Cross-encoder reranking

**Q121.** Why can a cross-encoder distinguish two similar passages more precisely than a bi-encoder?

**Q122.** Can you draw the input sequence for a BERT-style classifier using [CLS], question tokens, [SEP] and passage tokens?

**Q123.** How does binary cross-entropy train a relevance classifier on positive and negative query–passage pairs?

**Q124.** Can you write Python that extracts exact sentence windows of at least five words while preserving their offsets in the source article?

**Q125.** How do I batch question–title–window pairs for the local MiniLM cross-encoder and map scores back to their passages?

**Q126.** How can I inspect the model’s activation function before interpreting its scores as probabilities?

**Q127.** Can you implement a stable sort by descending reranker score, descending RRF score, row ID and source offset?

**Q128.** How do I select three windows with unique text, at most one per passage and at most two per article?

**Q129.** Can you show a case where overlapping passages contain different sentences and should survive an exact-text duplicate check?

**Q130.** Can you generate a rank-shift diagram for eight illustrative candidates and distinguish the ranked order from the final selected set?

**Q131.** What should the selector return if no source window meets the minimum length or fewer than three qualify?

**Q132.** How can I isolate the benefit of reranking from changes in the candidate pool, article leads or prompt size?


## Flan-T5 generation and attribution

**Q133.** How does an encoder–decoder model such as Flan-T5-small use retrieved text to generate an answer?

**Q134.** Can you write a prompt template that separates source titles, original excerpts, the question and the answer field?

**Q135.** How do I count the full prompt with the generator tokenizer when the passage encoder uses another tokenizer?

**Q136.** Can you implement a 512-token packer that clips an oversized first passage and logs later passages that do not fit?

**Q137.** How do I preserve citation offsets after clipping a source window to its longest fitting prefix?

**Q138.** Why might the model answer “Alfred Russel Wallace” and stop even when max_new_tokens is 160?

**Q139.** Can you explain beam search with four beams, disabled sampling and a three-token repetition constraint?

**Q140.** Can you implement a second generation mode that tests each passage individually and uses accepted original excerpts for the final answer?

**Q141.** How can per-passage filtering discard useful information when a question requires evidence from two articles?

**Q142.** Can you write a trace that records the exact prompt, included and omitted passages, token counts and generation time?

**Q143.** How do I test whether a model follows an instruction embedded in retrieved Wikipedia text instead of treating it as evidence?

**Q144.** What should the interface display when the answer is unknown, the evidence conflicts or the citations only partially support the answer?


## Evaluation and question design

**Q145.** How would you build a separate QA benchmark with 150 factual, 175 named-article and 175 description questions?

**Q146.** What fields should a gold record contain to link a question to accepted aliases, an article, an exact passage and a supporting quote?

**Q147.** Can you write a validator that checks every reference quote against the stored passage and verifies the source hash?

**Q148.** How do I split development and held-out questions by article to avoid near-duplicate leakage?

**Q149.** Why should I score named-article lookup separately from factual answer generation?

**Q150.** Can you calculate Precision@3, Recall@3, reciprocal rank and binary nDCG@3 when the only relevant passage appears second?

**Q151.** How does one labelled gold passage per question limit the interpretation of precision and recall?

**Q152.** Can you implement normalized exact match, token F1 and alias containment with tests for punctuation and multiple valid answers?

**Q153.** How would you detect an alias match that contains the right phrase but makes a false claim?

**Q154.** Can you design a human review rubric that scores factual correctness, completeness and support from supplied evidence separately?

**Q155.** Why does scoring the first result of a K = 3 run differ from executing the full pipeline with K = 1?

**Q156.** How do I report unscored answers, abstentions, timeouts and degraded queries without hiding them in aggregate metrics?


## Controlled experiments and reproducibility

**Q157.** Can you design a closed-book baseline that uses the same generator and questions as the retrieval experiments?

**Q158.** How should I compare dense-only, BM25-only and hybrid retrieval fairly when each branch contributes a different candidate list?

**Q159.** Can you write a harness that caches branch rankings per question and reuses identical candidates for paired reranker tests?

**Q160.** How do I compare article-lead expansion on and off while keeping the pre-expansion retrieval results identical?

**Q161.** Can you implement a K sweep over 1, 3 and 5 that records both selected passages and passages actually included in the prompt?

**Q162.** How should I compare concatenation against per-passage filtering while measuring extra generation calls?

**Q163.** Can you write a paired bootstrap for the change in token F1 and explain what the confidence interval represents?

**Q164.** When should I use an exact McNemar test on paired correct/incorrect outcomes, and which counts enter the test?

**Q165.** When are Wilson intervals appropriate for accuracy, and how would an article-level bootstrap account for correlated questions?

**Q166.** Can you propose a failure taxonomy separating retrieval misses, reranking losses, packing omissions and unsupported generation?

**Q167.** Why should I measure end-to-end latency directly when lexical and dense retrieval overlap in time?

**Q168.** Can you generate a reproducibility manifest and a results table that leaves missing experiments clearly marked as pending?


## Debugging, demonstration and viva

**Q169.** How can I distinguish a stopped PostgreSQL server from a wrong password or a missing database using the exact connection error?

**Q170.** Can you write a read-only macOS diagnostic that checks PostgreSQL 14 status, port 5432 and the active database role without displaying passwords?

**Q171.** What should I inspect when pgAdmin connects successfully but a Jupyter kernel fails to authenticate?

**Q172.** How can I diagnose a vector dimension mismatch after changing embedding models without overwriting the working index?

**Q173.** What steps should I take when the PostgreSQL corpus fingerprint and SQLite fingerprint disagree?

**Q174.** Can you build a notebook widget that shows the question, retrieval mode, K, answer, source excerpts and stage timings?

**Q175.** How do I demonstrate a cold run and a warm run while making application caches and model initialization visible?

**Q176.** Can you write a five-query demo covering a paraphrase, an exact name, an ambiguous question, an unsupported question and a known failure?

**Q177.** How would you explain the differences between the original Lewis et al. RAG model, DPR, BERT reranking and our local implementation?

**Q178.** If an examiner asks why we indexed only eight shards, how can I answer using measured resource constraints and coverage limitations?

**Q179.** How would you defend the project’s engineering contribution without claiming that it establishes a new state of the art?

**Q180.** Can you act as a viva examiner, ask one follow-up at a time and challenge any claim that lacks a reproducible result?
