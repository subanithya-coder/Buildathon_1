import os
import re
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from kg_builder import get_neo4j_graph, get_graph_stats

load_dotenv()

MD_FILE = "tnau_paddy_schemes.md"
FAISS_INDEX_DIR = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

class HybridRAGPipeline:
    def __init__(self, md_path: str = MD_FILE):
        self.md_path = md_path
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
        self.vector_store = self._load_or_build_vector_store()
        self.graph = get_neo4j_graph()

    def _load_or_build_vector_store(self) -> FAISS:
        if os.path.exists(FAISS_INDEX_DIR):
            vs = FAISS.load_local(
                FAISS_INDEX_DIR, self.embeddings, allow_dangerous_deserialization=True
            )
            self.total_chunks = len(vs.docstore._dict)
            return vs

        with open(self.md_path, "r", encoding="utf-8") as f:
            text = f.read()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_text(text)
        docs = [
            Document(page_content=c, metadata={"source": self.md_path, "chunk_id": i})
            for i, c in enumerate(chunks)
        ]

        vs = FAISS.from_documents(docs, self.embeddings)
        vs.save_local(FAISS_INDEX_DIR)
        self.total_chunks = len(docs)
        return vs

    def get_vector_stats(self) -> dict:
        return {
            "total_chunks": getattr(self, "total_chunks", self.vector_store.index.ntotal),
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        }

    def retrieve_vector_context(self, query: str, k: int = 4):
        return self.vector_store.similarity_search_with_score(query, k=k)

    def retrieve_kg_context(self, query: str, max_facts: int = 20):
        # Extract meaningful search terms from user query
        stopwords = {"what", "are", "the", "for", "under", "who", "how", "can", "with", "about", "that", "this"}
        tokens = [
            t.lower() for t in re.findall(r"[a-zA-Z0-9]+", query)
            if len(t) > 2 and t.lower() not in stopwords
        ]
        if not tokens:
            return [], []

        cypher = """
        MATCH (n)
        WHERE any(tok IN $tokens WHERE toLower(coalesce(n.name, '')) CONTAINS tok)
        WITH n LIMIT 10
        MATCH (n)-[r]-(m)
        RETURN n.name AS source, type(r) AS relation, m.name AS target,
               startNode(r) = n AS is_outgoing
        LIMIT $limit
        """
        rows = self.graph.query(cypher, params={"tokens": tokens, "limit": max_facts})

        facts = []
        matched_nodes = set()
        for row in rows:
            src = row["source"]
            rel = row["relation"]
            tgt = row["target"]
            matched_nodes.add(src)
            if row["is_outgoing"]:
                facts.append(f"({src}) --[{rel}]--> ({tgt})")
            else:
                facts.append(f"({tgt}) --[{rel}]--> ({src})")

        return facts, sorted(matched_nodes)

    def get_stats(self) -> tuple[int, int]:
        return get_graph_stats(self.graph)

    def answer(
        self,
        query: str,
        use_vector: bool = True,
        use_kg: bool = True,
        top_k: int = 4,
    ):
        vector_results = []
        kg_facts = []
        matched_nodes = []

        if use_vector:
            vector_results = self.retrieve_vector_context(query, k=top_k)

        if use_kg:
            kg_facts, matched_nodes = self.retrieve_kg_context(query)

        if use_vector and use_kg:
            mode = "Hybrid RAG (FAISS + Neo4j KG)"
        elif use_vector:
            mode = "Standard RAG (FAISS Vector Only)"
        elif use_kg:
            mode = "KG-RAG (Neo4j Knowledge Graph Only)"
        else:
            mode = "Direct LLM (No Retrieval)"

        context_blocks = []
        if use_kg:
            kg_text = "\n".join(kg_facts) if kg_facts else "No matching Neo4j Knowledge Graph facts found."
            context_blocks.append(f"### Neo4j Knowledge Graph Facts (Structured Relationships):\n{kg_text}")

        if use_vector:
            vector_text = (
                "\n\n---\n\n".join(
                    [
                        f"[Chunk {doc.metadata.get('chunk_id')} | Distance: {score:.3f}]\n{doc.page_content}"
                        for doc, score in vector_results
                    ]
                )
                if vector_results
                else "No matching FAISS document chunks found."
            )
            context_blocks.append(f"### Retrieved Document Chunks (FAISS Vector Search):\n{vector_text}")

        context_section = "\n\n".join(context_blocks) if context_blocks else "No external context retrieved."

        prompt = f"""
You are an expert assistant on Tamil Nadu Agriculture & Paddy Schemes (from the TNAU Agritech Portal).
Answer the user's question accurately using ONLY the provided context. If information is missing from the context, say so clearly.

{context_section}

### User Question:
{query}

Provide a clear, structured answer with bullet points where helpful (e.g., Subsidy/Incentive, Eligibility, Implementing Official).
"""
        response = self.llm.invoke(prompt)
        return {
            "mode": mode,
            "answer": response.content,
            "vector_results": vector_results,
            "kg_facts": kg_facts,
            "matched_nodes": matched_nodes,
        }