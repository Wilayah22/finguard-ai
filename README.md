# FinGuard AI

A grounded compliance assistant for Saudi financial regulation, built for the ITU AI Readiness Hackathon (Kingdom of Saudi Arabia).

## What it does
FinGuard AI answers questions across three scenarios — fraud advisory, corporate governance compliance, and FinTech licensing — using a RAG (Retrieval-Augmented Generation) pipeline grounded strictly in official Saudi regulatory documents. Every answer is labeled **Covered**, **Partially Covered**, or **Missing**, so the system is honest when the regulation doesn't address a question rather than guessing.

Mapped to the ITU-T Y.3172 ML pipeline framework (clause 8.1): SRC → Collector → Preprocessor → Model → Policy → Distributor → Sink.

## Knowledge base
- SAMA Anti-Fraud Rules for Finance Companies (2017)
- SAMA Counter-Fraud Framework (2022)
- CMA Corporate Governance Regulations
- Fintech Saudi — Fintech Company Guide to Enter the Saudi Market (v3.0)
- Personal Data Protection Law + Implementing Regulation
- Regulation on Personal Data Transfer Outside the Kingdom

## Tech stack
Python, Flask, sentence-transformers (all-MiniLM-L6-v2) for embeddings, cosine similarity search, Groq API (Llama 3.3 70B) for answer generation.

## Running locally
```bash
python3 -m venv venv
source venv/bin/activate
pip install pypdf sentence-transformers numpy flask groq
export GROQ_API_KEY="your-key-here"
python3 load_docs.py
python3 build_index.py
python3 app.py
```
Then open http://127.0.0.1:5000

## Disclaimer
Prototype built for hackathon demonstration purposes only. Not licensed financial or legal advice.
