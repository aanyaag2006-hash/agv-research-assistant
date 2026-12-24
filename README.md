# AGV Research Assistant

A Retrieval-Augmented Generation (RAG) application for answering technical questions about Automated Guided Vehicles (AGVs) using a curated knowledge base.

## Features
- Semantic search using sentence embeddings
- BM25 keyword retrieval
- Hybrid Reciprocal Rank Fusion
- Cross-encoder reranking
- Grounded answers generated using Groq LLM
- Citation validation and answer refinement
- Streamlit web interface

## Architecture
Documents → Chunking → Embeddings → Hybrid Retrieval → Reranking → LLM Answer → Citation Audit → Refined Answer

## Tech Stack
Python, Streamlit, Sentence Transformers, NumPy, BM25, Groq API

## Run Locally
1. Install dependencies:
   pip install -r requirements.txt

2. Set your Groq API key:
   export GROQ_API_KEY="your_api_key"

3. Run:
   streamlit run app.py
