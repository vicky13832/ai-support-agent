# AI Support Agent

An AI-powered customer support automation system that handles support tickets 24/7 by intelligently validating queries, retrieving similar past issues from a database of 8,000+ tickets, and generating empathetic, context-aware responses. It reduces support costs by up to 60% while improving response speed and consistency.

---

## Features
- **Intelligent Query Validation:** Automatically checks support tickets for completeness and accuracy.  
- **Semantic Search:** Finds similar past issues from a large ticket database using embeddings.  
- **Intent Classification:** Categorizes incoming queries to route them efficiently.  
- **Sentiment Analysis:** Detects user sentiment to tailor empathetic responses.  
- **Response Generation:** Uses AI to generate accurate and helpful answers with source citations.

---

## Tech Stack

**AI/ML**
- Groq API (Llama 3.1-8b-instant) – Response generation  
- Sentence-Transformers (all-MiniLM-L6-v2) – Embeddings  
- HuggingFace BART – Intent classification  
- HuggingFace DistilBERT – Sentiment analysis  

**Database & Search**
- ChromaDB – Vector storage & semantic search  
- Pandas – Data processing  

**Backend**
- Python 3.10+  
- Custom validation algorithms  

**Frontend**
- Streamlit – Web dashboard  
- Plotly – Data visualization  

**APIs**
- Groq Cloud API  
- HuggingFace Inference API  

---
