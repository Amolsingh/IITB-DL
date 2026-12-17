# Offline Wikipedia RAG

IIT Bombay · ePGD in AI and Data Science · Deep Learning

This project answers questions using a local English Wikipedia snapshot. It records which passages the system retrieved, which excerpts reached Flan-T5-small and what the model answered. These records let you investigate whether a wrong answer came from missing evidence or from the way the model used it.

## Where to start

| Goal | Start here | What you need |
|---|---|---|
| Understand the project | [Presentation](RAG_presentation.pptx) and [project report](IITB_Offline_RAG_Project_Report.pdf) | A slide or PDF viewer |
| Check the results | [500-question evaluation](docs/hybrid_rag/RAG_500_VALIDATION.md) and [saved summary](docs/hybrid_rag/rag_500_run/summary.json) | No database or model downloads |
| Recalculate metrics | Run only the last two code cells of [notebook 05](05_offline_wikipedia_hybrid_rag.ipynb) in order from the project root | Python and the saved evaluation files |
| Ask a new question | Run notebook 05 on a prepared machine | Local model files, populated PostgreSQL and the matching SQLite index |
| Build the system from scratch | Follow notebooks 01 through 05 below | Network access for setup, disk space and time for indexing |
| Compare pipeline variants | [Notebook 06](06_controlled_ablations.ipynb) | A working notebook 05 environment |

## Project documents

| File | What it contains |
|---|---|
| [Project_problem_statement.pdf](Project_problem_statement.pdf) | Assignment objectives and six expected deliverables. |
| [RAG_presentation.pptx](RAG_presentation.pptx) | The 28-slide project review. Slide 4 explains the computational constraints and slide 26 lists team contributions. |
| [IITB_Offline_RAG_Project_Report.pdf](IITB_Offline_RAG_Project_Report.pdf) | The full report, including theory, design choices, evaluation and question-level records. Page 11 explains why the index covers eight shards. |
| [RAG_knowledgeArticle_paper_analysis.md](RAG_knowledgeArticle_paper_analysis.md) | Reviews the RAG, DPR and BERT reranking papers and connects their methods to the project. Includes hypotheses, implementation choices and evaluation limitations. |
| [Questions_to_LLM.md](Questions_to_LLM.md) | Questions about RAG concepts, implementation and troubleshooting. The evaluation question banks are separate files under `docs/hybrid_rag/`. |
| [.gitignore](.gitignore) | Excludes large local assets, generated experiments, environments and notebook checkpoints from Git. |

## Notebooks and code

Run Jupyter from the directory containing this README so relative paths resolve correctly. For a new installation, follow the numbered order. Notebook 06 is optional.

| File | What it does | What to check before continuing |
|---|---|---|
| [01_download_english_wikipedia_dataset.ipynb](01_download_english_wikipedia_dataset.ipynb) | Downloads and validates the English Wikipedia snapshot, records its file inventory and selects the shard range. | The selected Parquet files are available under `data/wikipedia_snapshot/20231101.en/`. |
| [02_setup_rag_llm_flan_t5_small.ipynb](02_setup_rag_llm_flan_t5_small.ipynb) | Prepares the local Flan-T5-small model and tokenizer for answer generation. | The model loads locally from `models/flan-t5-small/`. |
| [03_setup_rag_retrieval_and_postgres.ipynb](03_setup_rag_retrieval_and_postgres.ipynb) | Prepares BGE and MiniLM, checks dependencies, connects to PostgreSQL and defines the storage schema. | Confirm the target database, schema and pgvector support before ingesting data. |
| [04_embed_wikipedia_shards_01_to_08.ipynb](04_embed_wikipedia_shards_01_to_08.ipynb) | Splits articles into overlapping passages, embeds missing passages, resumes from checkpoints, audits coverage and builds the HNSW and BM25 indexes. | The final cell reports that eight-shard storage is ready. This is the expensive build step. |
| [05_offline_wikipedia_hybrid_rag.ipynb](05_offline_wikipedia_hybrid_rag.ipynb) | Validates the existing stores, loads local models, runs search and generation, and provides the interactive question widget. Its final cells analyse saved results separately. | Inspect the answer alongside its prompt, selected excerpts and original source passages. |
| [06_controlled_ablations.ipynb](06_controlled_ablations.ipynb) | Loads the required setup cells from notebook 05 and compares retrieval, reranking and generation settings. | Start with the five-question smoke test. Larger experiments have separate switches. |
| [06_controlled_ablations.py](06_controlled_ablations.py) | Supplies the experiment functions used by notebook 06. Reuses candidate pools, resumes runs and generates summaries and review sheets. | Use it through notebook 06. It expects objects from notebook 05 in the same Python session. |

## How a question becomes an answer

1. **Prepare the evidence.** Each PostgreSQL `chunks` row holds one passage, source identifiers, title, URL, character offsets and a 384-dimensional embedding. Overlapping passages can belong to the same article.
2. **Search in parallel.** BGE encodes the question for cosine search over the pgvector HNSW index. SQLite FTS5 uses BM25 to find matching words. Each branch returns up to 50 candidates.
3. **Combine ranks.** Reciprocal rank fusion adds `1 / (60 + rank)` for each branch that found a passage. The pipeline keeps 30 candidates and can add introductory passages from up to ten matched articles.
4. **Select evidence.** MiniLM scores question–excerpt pairs. The main evaluation uses three distinct passages, with at most two from one article.
5. **Generate and inspect.** Flan-T5-small receives the question and excerpts within a 512-token input budget. The main run concatenates evidence. The widget also supports generating from separate excerpts. A source link identifies the supplied evidence. It does not establish that the answer is correct.

## Setup and operation

A Git checkout includes the notebooks and saved evaluation evidence. It excludes the model weights, local corpus, database contents and generated indexes. You can review the results immediately. Live inference requires those assets.

### First setup

Use a Python environment with Jupyter and widget support. The following is a starting point for a new environment on macOS or Linux. The project does not include a pinned environment lockfile.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab ipywidgets huggingface-hub pyarrow numpy \
  'psycopg[binary]>=3.2' pgvector sentence-transformers torch transformers sentencepiece
python -m jupyter lab
```

- Select the kernel for the environment where you installed the packages. Notebook 03 also checks for missing dependencies.
- Start PostgreSQL and make sure the server has pgvector with support for `halfvec` and HNSW. The Python package alone does not install the server extension. Python’s SQLite library must support FTS5.
- Use a database account with the required setup permissions. Keep credentials outside version control. The notebooks can prompt for the password.
- If the project or database is elsewhere, set the following variables **before** starting Jupyter. Replace the example connection settings as needed.

```bash
export RAG_PROJECT_DIR="$PWD"
export RAG_PG_DSN="host=localhost dbname=rag_vectors"
export RAG_PG_SCHEMA="rag_wiki_bge_full_v1"
```

The historical schema name contains `full`, but the working index covers only shards 00000–00007. The team processed 1,250,310 articles into 5,665,798 passages. Generating embeddings took about five days and indexing took another one to two days on the project hardware. These estimates cover preparation. The aligned SQLite BM25 index alone took about six minutes. Processing the other 33 shards would have exceeded the available computing time.

### Returning to an existing installation

1. Start PostgreSQL and open notebook 05 in the project environment.
2. Leave `RUN_INGEST` and `BUILD_INDEX` false. Leave optional evaluation flags off for an interactive demo.
3. Run the setup and widget cells in order. Try **With whom did Darwin jointly publish his theory of evolution?** The expected answer is **Alfred Russel Wallace**.
4. Inspect the selected source sentence and prompt. If the expected evidence is missing, check retrieval before changing the generator.

If validation fails, check the database, schema, model folders and matching eight-shard SQLite file first. The older full-Wikipedia index uses different passage boundaries and IDs. Substituting it can invalidate the merged rankings.

## Reviewing the saved evaluation

The main run completed all 500 questions across 400 articles. The expected article appeared in 451 prompts (90.2%) and the labelled passage in 431 (86.2%). Median response time was 1.61 seconds. These are retrieval and runtime measures.

| Question group | Questions | Expected article in prompt | Answer containing an accepted alias |
|---|---:|---:|---:|
| Factual development questions | 150 | 137 | 104 (69.3%) |
| Named article descriptions | 175 | 166 | No answer keys |
| Description-based lookups | 175 | 148 | 93 (53.1%) |

Only 325 questions have answer references. On the factual development set, 89 answers matched a reference exactly. An alias can appear within a longer response, so alias matching is less strict. The factual questions informed development, and some lookup questions reuse source wording. These results cannot establish performance on an independent test set or on all Wikipedia articles.

### Trace one question

Start with [Q031’s candidates](docs/hybrid_rag/rag_500_run/candidates/Q031.json). Search for `Q031` in the [question bank](docs/hybrid_rag/rag_test_questions_500.json), [generation traces](docs/hybrid_rag/rag_500_run/rag_500_generation_traces.jsonl) and [results](docs/hybrid_rag/rag_500_run/rag_500_results.json). Compare the expected evidence with the retrieved candidates, the excerpts that reached the model and the final answer.

### Guide to `docs/hybrid_rag/`

| Files | Purpose |
|---|---|
| [HYBRID_RAG_GUIDE.md](docs/hybrid_rag/HYBRID_RAG_GUIDE.md) | Architecture, model revisions, ranking settings, index alignment and operating instructions. |
| [HYBRID_VALIDATION.md](docs/hybrid_rag/HYBRID_VALIDATION.md), [hybrid_validation.json](docs/hybrid_rag/hybrid_validation.json), [hybrid_boundary_tests.json](docs/hybrid_rag/hybrid_boundary_tests.json), [hybrid_domain_evaluation.json](docs/hybrid_rag/hybrid_domain_evaluation.json) | Earlier hybrid retrieval checks, edge cases and performance by domain. |
| [GROUNDED_GENERATION_VALIDATION.md](docs/hybrid_rag/GROUNDED_GENERATION_VALIDATION.md), [grounded_generation_validation.json](docs/hybrid_rag/grounded_generation_validation.json), [grounded_fusion_smoke_tests.json](docs/hybrid_rag/grounded_fusion_smoke_tests.json) | Generation checks and examples comparing context assembly methods. |
| [rag_answer_contract_tests.json](docs/hybrid_rag/rag_answer_contract_tests.json), [rag_correction_regressions.json](docs/hybrid_rag/rag_correction_regressions.json) | Checks of answer formatting and previously observed failure cases. |
| [150 questions in Markdown](docs/hybrid_rag/hybrid_rag_questions_150.md) or [JSON](docs/hybrid_rag/hybrid_rag_questions_150.json) | Curated factual development bank for reading or programmatic use. |
| [500 questions in Markdown](docs/hybrid_rag/rag_test_questions_500.md) or [JSON](docs/hybrid_rag/rag_test_questions_500.json) | Expanded diagnostic bank with question groups and source references. |
| [build_rag_500_questions.py](docs/hybrid_rag/build_rag_500_questions.py) | Builds the larger bank from the factual bank, Parquet files and PostgreSQL records. |
| [evaluate_rag_500.py](docs/hybrid_rag/evaluate_rag_500.py) | Historical runner for the 500-question experiment. It executes fixed notebook cell numbers. Several now refer to Markdown in the current notebook 05. Check the setup cell mapping before rerunning and use a new output directory. |
| [RAG_500_VALIDATION.md](docs/hybrid_rag/RAG_500_VALIDATION.md) | Main evaluation protocol, corrections, results and limitations. |

### Guide to `docs/hybrid_rag/rag_500_run/`

| Files | Purpose |
|---|---|
| [manifest.json](docs/hybrid_rag/rag_500_run/manifest.json), [status.json](docs/hybrid_rag/rag_500_run/status.json), [summary.json](docs/hybrid_rag/rag_500_run/summary.json) | Run inputs and hashes, completion status and aggregate metrics. |
| [tested_notebook.ipynb](docs/hybrid_rag/rag_500_run/tested_notebook.ipynb), [delivery_verification.json](docs/hybrid_rag/rag_500_run/delivery_verification.json) | Archived notebook used for the run and the recorded comparison with the delivered notebook at that time. |
| [candidates/](docs/hybrid_rag/rag_500_run/candidates/) | One JSON file per question, from `Q001.json` through `Q500.json`. Each records retrieval candidates for that question. |
| [rag_500_generation_traces.jsonl](docs/hybrid_rag/rag_500_run/rag_500_generation_traces.jsonl) | One JSON record per line showing evidence and generation details. |
| [rag_500_results.json](docs/hybrid_rag/rag_500_run/rag_500_results.json) | Per-question answers and retrieval outcomes. |
| [metrics_review_sample.json](docs/hybrid_rag/rag_500_run/metrics_review_sample.json), [metrics_reviews.json](docs/hybrid_rag/rag_500_run/metrics_reviews.json) | The sample and ratings for a 15-answer AI-assisted review. Independent human verification remains pending. |

## Experiments and local files

Notebook 06 starts with a five-question smoke test. Its ten configurations explore the effect of retrieval, reranking, context size and evidence combination. The smoke test is preliminary. The 500-question main run evaluates one configuration. It does not compare all ten configurations across 500 questions.

Use `RUN_INDOMAIN` for the larger project-bank experiment and `RUN_HELDOUT` for Natural Questions Open. The optional download cell requires the Python `datasets` package and internet access unless `data/nq_open_validation.jsonl` already exists. The experiment harness writes summaries and review sheets under the selected output directory.

The following paths are local to a prepared machine. A new checkout may not contain them.

| Path | Role |
|---|---|
| `data/wikipedia_snapshot/` | Snapshot documentation, download selection, subset metadata and the English Parquet files. |
| `data/wikipedia_pgvector_8shards_bm25.sqlite` | Active lexical index. Its row IDs match PostgreSQL passage IDs. |
| `data/rag_setup_connection.json`, `data/postgres.pgpass` | Private connection settings and credentials. Keep these out of submissions and Git. |
| `data/pgvector_full_job/` | Earlier ingestion and indexing helpers, progress reports, process IDs, locks and logs. Notebook 04 contains the current build sequence. |
| `data/wikipedia.jsonl`, `data/eval_questions.jsonl`, `data/index.sqlite`, `data/*manifest.json` | Earlier corpus, evaluation and index artifacts. Use the eight-shard configuration for the current demo. |
| `data/full_wikipedia_bm25.sqlite` and associated SQLite files | Older full-corpus lexical index. Notebook 05 uses the aligned eight-shard file instead. |
| `models/model_manifest.json`, `models/bge-small-en-v1.5/`, `models/ms-marco-MiniLM-L6-v2/`, `models/flan-t5-small/` | Model metadata, semantic encoder, cross-encoder reranker and answer generator. |
| `results/runs/`, `results/latest_run.json`, `results/full_wikipedia_*/` | Historical runs, predictions, manifests, metrics and a local run pointer. Use the saved 500-question folder for the reported study. |
| `results/retrieval_comparison_20261023/` | Earlier retrieval comparison, including the assessment, notebook snapshots, timings, changed answers, summaries and plot. |
| `.venv/`, `.vscode/` | Local Python environment and editor settings. |

## Team

| Member | Roll number | Contribution |
|---|---|---|
| Anirban Bhaduri | x3anb452 | Data ingestion and chunking |
| Anubhav Anjan | x3ana642 | Retrieval and fusion |
| Ashutosh Chittora | x3asc361 | Reranking and generation |
| Amol Singh | x3ams186 | Integration and evaluation |
