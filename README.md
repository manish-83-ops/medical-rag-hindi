
#  Multilingual Medical Q&A RAG System

Ask questions about medical documents in **Hindi or English** and get accurate answers — powered by RAG.

##  Problem
Rural doctors and patients in India struggle with complex English medical reports. This tool bridges that gap by allowing questions in Hindi and returning answers in the same language.

##  Demo
[Live Demo](https://huggingface.co/spaces/riotMANISH/medical-rag-hindi) ← will add after deployment

##  How It Works
Medical PDF → Extract Text → Chunk → Embed (Multilingual Model)

↓

User Question (Hindi/English) → Embed → ChromaDB Vector Search

↓

Top 3 Relevant Chunks + Question

↓

Sarvam AI API

↓

Clean Answer in Same Language

##  Tech Stack
- **PyMuPDF** — PDF text extraction
- **sentence-transformers** — Multilingual embeddings (Hindi + English)
- **ChromaDB** — Vector database for semantic search
- **Sarvam AI API** — Indian language LLM for answer generation
- **Streamlit** — Frontend UI

##  Features
- Upload any medical PDF
- Ask questions in Hindi or English
- Get answers in the same language
- See retrieved source chunks for transparency

##  Run Locally
```bash
pip install pymupdf chromadb sentence-transformers streamlit requests
streamlit run app.py
```

##  What I Learned
- How RAG pipelines work end to end
- Cross-lingual semantic search using multilingual embeddings
- Vector databases and similarity search
- Prompt engineering for Indian language models

##  Future Improvements
- Voice input in Hindi
- Multi-document support
- Better chunking strategies for medical text
- Fine-tuned embeddings on medical Hindi data

## 👨‍💻 Built By
Manish — First year ECE student at BIT Mesra
Building towards Indian language AI
