# Tesla-Financial-Report-RAG-System
A document retrieval and question answering system that processes Tesla's annual reports (2014-2024) excluding the year "2021" using advanced NLP techniques. The system combines vector embeddings with large language models to provide accurate, cited responses about Tesla's financial performance, business metrics, and strategic developments.

## Project Overview

This system processes Tesla's annual reports and enables natural language queries about the company's financial performance, business metrics, and strategic developments. Users can ask complex questions and receive accurate, source-cited answers from the comprehensive document collection.

## Key Features

- **Document Processing**: Automated extraction and chunking of PDF annual reports
- **Semantic Search**: BGE-M3 embeddings for intelligent document retrieval
- **Reranking**: Cross-encoder model for improved retrieval accuracy
- **Local LLM Integration**: Uses Ollama with Llama 3.1 for answer generation
- **Source Citations**: All responses include page-level citations
- **Comprehensive Testing**: Multiple query categories for system validation

## Technology Stack

- **PDF Processing**: PyMuPDF for text extraction
- **Vector Database**: ChromaDB for persistent storage
- **Embeddings**: BAAI/bge-m3 sentence transformer
- **Reranking**: Cross-encoder/ms-marco-MiniLM-L-6-v2
- **LLM**: Ollama Llama 3.1:8b
- **Language**: Python with Jupyter Notebook

## Prerequisites

- Python 3.8+
- Ollama installed locally
- Tesla annual reports (PDF format)

## Usage

1. **Process Documents**: Run the PDF extraction and chunking cells
2. **Initialize RAG System**: Set up ChromaDB and embedding models
3. **Query the System**: Use natural language questions about Tesla's financials

### Example Queries:
- "What was Tesla's automotive revenue in Q4 2024?"
- "How did Tesla's gross margins change from 2022 to 2023?"
- "Compare Model 3 delivery numbers between 2022 and 2023"

## System Performance

The system processes 10 years of Tesla annual reports (~2,000+ pages) and provides:
- Fast semantic search across document collection
- Accurate answer generation with source citations
- Support for complex financial and operational queries

## Key Components

- **Document Ingestion**: Automated PDF processing pipeline
- **Chunking Strategy**: Overlapping text chunks for context preservation
- **Hybrid Retrieval**: Vector similarity + reranking for precision
- **Answer Generation**: Structured prompts with citation requirements

