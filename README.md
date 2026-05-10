# Tesla Financial Report RAG System

A retrieval-augmented generation (RAG) system for querying Tesla's annual reports (2014–2024, excluding 2021) using natural language. The system combines hybrid search, reranking, and a local LLM to return accurate, page-cited answers across 10 years of financial data (~18,600 chunks from 2,345 pages).

---

## How It Works

```
User Query
    │
    ▼
Query Preprocessing
(acronym expansion: "FSD" → "full self driving", year extraction, whitespace normalization)
    │
    ▼
Hybrid Retrieval
├── Vector Search    → BGE-M3 embeddings queried via ChromaDB (cosine similarity)
└── BM25 Keyword     → BM25Okapi index over all chunks (term frequency)
    │
    ▼
RRF Fusion
(Reciprocal Rank Fusion combines both ranked lists without needing score normalization)
    │
    ▼
Cross-Encoder Reranking
(ms-marco-MiniLM-L-6-v2 rescores top candidates for precision)
    │
    ▼
Contextual Chunk Expansion
(retrieves ±1 neighboring chunks from the same page for context continuity)
    │
    ▼
Answer Generation
(Llama 3.1:8b via Ollama, prompted with retrieved context + citation requirement)
    │
    ▼
Answer + Page-Level Citations
```

---

## Retrieval Performance

Evaluated on 15 labeled queries across financial, operational, and narrative categories:

| Metric     | Score | What it means                          |
|------------|-------|----------------------------------------|
| Hit@1      | 0.800 | Correct year retrieved as top result   |
| Hit@3      | 0.867 | Correct year in top 3 results          |
| Hit@5      | 0.867 | Correct year in top 5 results          |
| Recall@5   | 0.867 | % of relevant years found in top 5     |
| MRR        | 0.833 | Mean Reciprocal Rank across all queries |

Failure cases were temporally ambiguous queries (e.g. "Tesla factory locations in 2022" retrieved 2016 documents where factories were first mentioned), which points to a known limitation of year-based filtering on historically consistent facts.

---

## Key Design Decisions

**Why BGE-M3 over OpenAI embeddings?**
BGE-M3 runs locally at zero cost and handles Tesla's mixed vocabulary (financial metrics, technical specs, legal language) well. For a 10-year document corpus that only needs to be indexed once, local inference is practical and avoids API dependency.

**Why RRF over weighted score averaging?**
BM25 scores are unbounded and query-length dependent; cosine similarity is bounded between 0 and 1. Combining them with a fixed weight ratio would require tuning. RRF only uses rank positions, making it robust to score distribution differences between the two retrievers without any hyperparameter tuning.

**Why 500-char chunks with 50-char overlap?**
Annual reports mix dense numeric tables with long narrative paragraphs. 500 characters keeps a financial statement row plus its surrounding label context within a single chunk. The 50-character overlap prevents metric values from being split across chunk boundaries.

**Why contextual chunk expansion after reranking?**
The reranker finds the most relevant chunk, but a single 500-char chunk often lacks the sentence before or after that completes the answer (e.g. a revenue figure with its year label on the preceding line). Expanding by ±1 neighbor on the same page recovers that context without inflating the retrieval pool before scoring.

---

## Tech Stack

| Component        | Tool                                  |
|------------------|---------------------------------------|
| PDF Extraction   | PyMuPDF                               |
| Vector Store     | ChromaDB (persistent)                 |
| Embeddings       | BAAI/bge-m3 (sentence-transformers)   |
| Keyword Search   | BM25Okapi (rank-bm25)                 |
| Reranker         | cross-encoder/ms-marco-MiniLM-L-6-v2  |
| LLM              | Llama 3.1:8b via Ollama (local)       |
| Language         | Python 3.8+, Jupyter Notebook         |

---

## Setup

**Prerequisites**
- Python 3.8+
- [Ollama](https://ollama.com) installed with `llama3.1:8b` pulled
- Tesla annual report PDFs named `NASDAQ_TSLA_<year>.pdf` in your data folder

**Install dependencies**
```bash
pip install pymupdf chromadb sentence-transformers ollama rank-bm25 matplotlib pandas torch
```

**Configure paths**

In the notebook, update the config cell:
```python
PDF_FOLDER = '/your/path/to/tesla/pdfs'
LLM_MODEL = 'llama3.1:8b'
```

**Run**
1. Run `process_and_store_pdfs()` once to index all documents into ChromaDB (~18,600 chunks)
2. Use `query_tesla_reports(question)` for any subsequent query

---

## Example Queries

```python
query_tesla_reports("What was Tesla's total revenue in 2024?")
# → $97,690M with citations to NASDAQ_TSLA_2024.pdf

query_tesla_reports("Compare Tesla's revenue between 2020 and 2024")
# → Cross-year retrieval with citations from both years

query_tesla_reports("What supply chain risks does Tesla face?")
# → Narrative answer with citations across multiple report years
```

---

## Evaluation

The system includes a labeled test suite (`create_evaluation_dataset`) with 15 queries spanning:
- Single-year financial lookups (revenue, net income, R&D spend)
- Cross-year comparative queries
- Narrative/qualitative queries (risk factors, strategy, competition)
- Precision queries (specific metrics, exact figures)

Run evaluation:
```python
evaluate_rag_system()
```

---

## Known Limitations

- **2021 excluded**: The 2021 annual report is not in the corpus; queries about 2021 return a clear "not available" message.
- **Numeric extraction is LLM-dependent**: The LLM occasionally misparses table values (observed in visualization cells where some revenue figures were clearly wrong). A dedicated table extraction step would improve precision on structured financial data.
- **Local LLM tradeoff**: Llama 3.1:8b is fast and free but less capable than GPT-4 class models on complex multi-step financial reasoning.
