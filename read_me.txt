tn_agri_hybrid_rag/
├── requirements.txt
├── .env
├── scraper.py          # Step 1: Scrapes TNAU portal -> tnau_paddy_schemes.md
├── kg_builder.py       # Step 2a: Extracts Entities & Relationships -> Knowledge Graph
├── hybrid_rag.py       # Step 2b: Combines FAISS Vector Search + KG Traversal
└── app.py              # Step 3: Streamlit Chatbot with Hybrid RAG Toggles