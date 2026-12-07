# GST RAG

Question answering over the GST Council's official FAQs, with every answer cited and every design choice measured.

On a held-out test set it answers **93% of answerable questions correctly with a citation to the right FAQ 96% of the
time, refuses 17 of 17 questions the FAQs cannot answer, and wrongly refuses none**. Retrieval puts the right FAQ first
**97.5% of the time** after re-ranking. A free local embedding model, fine-tuned on synthetic questions on a laptop
CPU, **out-retrieves Gemini's embedding API** (top-1 91.0% vs 88.4%), checked for leakage. Every number below comes
from a command in [Run it](#run-it), with settings tuned on a dev split and results reported on a test split.

> A study project. Answers come only from the GST Council's published FAQs and are not tax advice. The FAQ documents
> belong to the GST Council: `gst-rag ingest` downloads them; they are never committed to this repository.

```mermaid
flowchart LR
  Q[Question] --> G{Retrieval score<br/>above dev-tuned gate?}
  G -- no --> R[Refuse: not in the FAQs]
  G -- yes --> D[Gemini embeddings<br/>2 vectors per FAQ] --> RR[LLM re-ranker<br/>top 10 -> top 5] --> A[Answer with citations<br/>Gemini 2.5 Flash]
  A --> V{Every citation in<br/>the retrieved set?} -- no --> R
  V -- yes --> OUT[Answer + sources<br/>with PDF page links]
  subgraph Postgres
    PV[(pgvector<br/>HNSW)] --- KG[(knowledge graph<br/>113 entities)] --- FT[(full-text)]
  end
  D -.-> PV
```

## Results

All on the **test split** (155 everyday questions, 16 multi-hop questions, 17 unanswerable), with settings chosen on
the separate **dev split**.

### Retrieval

| Retriever | R@1 | R@5 | MRR | Multi-hop: both FAQs in top 5 |
|---|---:|---:|---:|---:|
| BM25 with GST-aware tokenizer | 0.664 | 0.877 | 0.753 | 0.312 |
| Gemini embeddings, one vector per FAQ | 0.871 | 0.987 | 0.920 | 0.750 |
| **Gemini embeddings, two vectors per FAQ** (question + full text) | **0.884** | 0.981 | **0.930** | 0.688 |
| Hybrid BM25 + embeddings (RRF), tuned on dev | 0.884 | 0.981 | 0.930 | 0.688 |
| **+ LLM re-ranker** (fixed sample of 40 + all multi-hop) | **0.975** | 0.975 | **0.975** | **0.812** |

### Answers (pipeline: embeddings + re-ranker + guarded answering)

| | |
|---|---|
| Correct (LLM judge against the reference FAQ) | **52 / 56** (3 partial, 1 wrong) |
| Faithful: every claim supported by a cited FAQ | **53 / 56** |
| Cites the FAQ that holds the answer | **54 / 56** |
| Refuses questions the FAQs do not cover (income tax, PF, company law ...) | **17 / 17** |
| Wrongly refuses an answerable question | **0 / 56** |

## What I found (and what did not work)

**1. Hybrid search did not help here, and the tuning said so.** Most RAG guides add BM25 to embeddings by default. The
dev-set grid search included a BM25 weight of zero and chose it: with questions written in users' own words (median
word overlap with the FAQ's question is 0.27), keyword matching adds nothing on top of good embeddings. BM25 stays in
the code as a baseline and for queries that quote form numbers.

**2. Two vectors per FAQ beat one.** Each FAQ is embedded twice, its question alone and its full text, and scored by
the better match. A user's question usually resembles the FAQ's question more than its answer: MRR 0.930 vs 0.920.

**3. The re-ranker is the biggest single gain.** Showing an LLM the top 10 and asking for the order raised top-1
accuracy from 90.0% to 97.5% on the sample, and multi-hop coverage from 69% to 81%. The re-ranker can only reorder:
ids it invents are ignored and anything it drops keeps its place, so a bad reply cannot lose the right answer.

**4. The knowledge graph helps multi-hop questions, and costs a little elsewhere.** FAQs are linked through the forms,
sections, rules, notifications and circulars they mention (exact patterns, no model calls), including parent links
(section 54(3) -> section 54). Pulling in graph neighbours of the top results raises "both FAQs in the top 5" for
multi-hop questions from **69% to 88%**, but lowers single-question MRR by about one point:

| Graph weight | Test MRR (single) | Test multi-hop both@5 |
|---:|---:|---:|
| 0 | 0.930 | 0.688 |
| 0.20 | 0.921 | 0.812 |
| 0.35 | 0.921 | **0.875** |

The dev split could not see this gain (its 8 multi-hop questions were already 7/8 solved without the graph), so the
tuned pipeline leaves the graph off. I did not switch it on after seeing the test result, because that would be tuning
on the test set. Routing multi-part questions to the graph is the obvious next step.

**5. The first answering prompt was too cautious.** It wrongly refused 5 of 56 answerable questions: in 4 of them the
right FAQ was retrieved, but the model said "not found" because the FAQ answered only part of the question. A revised
prompt (answer what the FAQs do say, and say what they do not cover) was checked on dev first (0/33 wrongful refusals,
8/8 unanswerable still refused) and then run on test: correct answers rose from 48 to 52 of 56. The trade-off is
visible too: faithfulness moved from 50/51 to 53/56.

**6. The refusal gate is set from data.** The highest-scoring dev question the FAQs cannot answer scored 0.630, the
lowest-scoring answerable one 0.644. The gate sits in the middle of that gap and is checked before re-ranking, so an
off-topic question costs no model call.

## How it is built

**Ingestion** (`ingest.py`). The two PDFs use five layouts: tables, sub-headings inside tables, questions continuing
across page breaks, numbered text in three styles (`1.`, `Q1.`, `Q.9`), and a browser printout whose headers and footers
would otherwise end up inside answers. Each quirk has a test. Result: 221 Q&As, none empty, none containing another
question. One question in the source ends with a full stop instead of `?`; `Ans.` also ends a question for that reason.

**Test set** (`golden.py`, `eval/golden.jsonl`). 220 questions in a small business owner's words, one per FAQ, written
by Gemini and **rejected if they copy the FAQ's wording** (content-word overlap above 0.6 is rewritten; median 0.27).
24 multi-hop questions written for FAQ pairs that the graph links. 25 hand-written questions the FAQs cannot answer.
Split 30% dev / 70% test, stratified by section, with a fixed seed. The file holds only our questions and FAQ ids.

**Tuning** (`evaluate.py`). Grid search on dev only: RRF constant, BM25 weight (including zero), graph weight and seeds,
refusal threshold. Settings are saved to `eval/settings.json` and used by the API.

**Answering** (`answer.py`). Three guards: refuse before calling the model when retrieval is weak; drop any citation
that is not in the retrieved set; refuse if no valid citation remains, so an uncited claim is never shown.

**Storage** (`store.py`). One Postgres holds the text (with full-text search), the vectors (pgvector, HNSW index per
vector kind) and the graph (entity and link tables, queried in SQL). `gst-rag pg-check` confirms Postgres returns the
same results as the in-memory index: **40/40 vector searches and 28/28 graph lookups identical**.

**Cost control.** Every model call goes through an on-disk cache keyed by model and input, so re-running an evaluation
costs nothing and gives the same numbers. Test questions are written eight FAQs per call; embeddings are batched; the
re-ranker uses a smaller model (`gemini-3.5-flash-lite`); the judge grades five answers per call. Building the test set
took 35 calls.

## Fine-tuning a free local embedding model

Gemini embeddings are the best off-the-shelf retriever here, but they need an API key and send every query to Google. Can a free
33M-parameter model running on a laptop CPU close the gap? `gst-rag finetune` tries:

1. **Training questions.** Gemini writes 3 questions per FAQ in three styles (an accountant's precise question, a
   first-time online seller describing their situation, a 3-7 word search-box query): 639 questions for 213 FAQs, 28 calls, separate from the test set.
2. **Hard negatives.** Each question is paired with its FAQ and with a *wrong* FAQ that BM25 ranks highly for it, so
   the model learns to tell apart FAQs that share words, not just FAQs on different topics.
3. **Training.** `BAAI/bge-small-en-v1.5`, contrastive loss with in-batch negatives, 3 epochs. The cached
   (GradCache) version of the loss keeps the batch of 16 while encoding 4 texts at a time, so training fits in about
   1 GB of RAM; the first attempt with the plain loss ran out of memory.

**Two ways to test it.** Test questions are never used for training (exact matches are filtered out), but the
training questions can still *paraphrase* them: for the same FAQ, the closest training question shares a median of
50% of a test question's content words, and 29 of 155 share more than 60% ("rooms under 7500 rupees, do I charge 18
percent?" vs "is 18 percent tax applicable on hotel rooms costing up to 7500 rupees?"). So two models are trained:

- **strict**: trained only on the 66 dev-split FAQs, tested on the other FAQs, which it has never seen in any form.
  This measures whether fine-tuning carries over to *new* FAQs.
- **all FAQs**: trained on synthetic questions for every FAQ, the realistic setup for a fixed document set (you
  fine-tune on the documents you are going to search). Its test score could be inflated by the paraphrases, so it is
  checked separately below.

| Embedding model (test split, 155 questions, two vectors per FAQ) | R@1 | R@5 | MRR | Cost |
|---|---:|---:|---:|---|
| bge-small, untuned | 0.774 | 0.968 | 0.851 | free, local |
| bge-small fine-tuned, strict (test FAQs unseen) | 0.813 | 0.981 | 0.880 | free, local |
| Gemini `gemini-embedding-001` | 0.884 | 0.981 | 0.930 | API |
| **bge-small fine-tuned, all FAQs** | **0.910** | **0.994** | **0.946** | free, local |

**Is the all-FAQ result leakage?** Splitting the test questions by how closely any training question paraphrases
them says no:

| Test questions | n | untuned R@1 | strict R@1 | all-FAQ R@1 | Gemini R@1 |
|---|---:|---:|---:|---:|---:|
| low overlap with training questions (at most 60%) | 126 | 0.754 | 0.794 | **0.897** | 0.865 |
| high overlap (above 60%) | 29 | 0.862 | 0.897 | 0.966 | 0.966 |

On the 126 questions that no training question paraphrases closely, the fine-tuned model still beats Gemini (MRR
0.938 vs 0.918). On the 29 close paraphrases the two tie. The gain comes from adapting to this set of FAQs, not
from having seen the test questions.

**What this means.** For a fixed set of documents, a free 33M-parameter model, fine-tuned for about 45 minutes on
a laptop CPU with 28 API calls' worth of synthetic questions, retrieves better than a commercial embedding API, and
runs locally with no per-query cost and no data leaving the machine. For documents it was not trained on (strict),
it still improves on the untuned model (top-1 +3.9 points), but stays behind Gemini: when new FAQs are published,
regenerate questions and fine-tune again.

`gst-rag finetune` / `gst-rag finetune --strict` train the models from the cached training questions (the models are
not committed) and `gst-rag finetune-compare` reproduces the first table. The overlap split is in
`eval/finetune-overlap-split.json`.

## Run it

```bash
pip install -e ".[dev,postgres,api]"        # add ,local for fine-tuning (PyTorch CPU)
cp .env.example .env                         # add GEMINI_API_KEY
docker compose up -d                         # Postgres 17 + pgvector on port 5433
gst-rag ingest                               # download and split the FAQs
gst-rag golden                               # build the test set (35 cached model calls)
gst-rag eval --split test                    # tune on dev, report on test
gst-rag ask "Can I sell through Amazon in another state without a separate registration?"
gst-rag pg-load && gst-rag pg-check          # load Postgres and check it matches
gst-rag finetune && gst-rag finetune-compare   # optional: local model on CPU, ~45 min
gst-rag serve                                # web UI and API on http://127.0.0.1:8000
pytest -q                                    # no API key or network needed
```

## Layout

```
src/gst_rag/
  ingest.py     download the PDFs, split five layouts into Q&A records
  text.py       GST-aware tokenizer: REG-01, 54(3), 18% stay whole; ITC, ECO, GTA... expanded
  bm25.py       Okapi BM25
  llm.py        Gemini text and embeddings (cached, rate-limited, retried), local and test embedders
  retrieve.py   BM25, two-vector dense, RRF hybrid, graph expansion, LLM re-ranker
  graph.py      knowledge graph of forms, sections, rules, notifications, circulars, concepts
  answer.py     guarded answering with citations and refusals
  golden.py     test-set builder with the copy check
  evaluate.py   dev tuning, retrieval metrics, LLM-judged answer quality
  finetune.py   synthetic training data with hard negatives, fine-tuning, comparison
  store.py      Postgres: pgvector, full-text, graph tables, parity check
  api.py        FastAPI: /ask, /search, /health, and the web page in static/
eval/           test set, settings chosen on dev, result files
tests/          parsers, tokenizer, retrieval, guards, graph, copy check, Postgres
```

## Limits

- 221 FAQs is a small corpus; the evaluation is enough to compare designs, not to claim general accuracy.
- The test questions are LLM-written (with a copy check), and answers are graded by an LLM judge. A human-written
  test set would be stronger. Judge and answerer are the same model family, which may flatter the answers slightly.
- The re-ranker and answer numbers use samples (40 single questions plus all multi-hop and unanswerable ones) to keep
  API use low; the retrieval table uses all 155 test questions.
- The FAQs are a snapshot of two documents; newer circulars are not covered.
