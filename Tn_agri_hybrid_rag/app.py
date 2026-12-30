import os
import shutil
import streamlit as st
from scraper import scrape_tnau_schemes, OUTPUT_FILE
from kg_builder import build_knowledge_graph
from hybrid_rag import HybridRAGPipeline, CHUNK_SIZE, CHUNK_OVERLAP

st.set_page_config(page_title="TN Agri Schemes Chatbot (Hybrid RAG)", page_icon="🌾", layout="wide")

st.title("🌾 Tamil Nadu Paddy Schemes Chatbot")
st.caption("Powered by **OpenAI** + **FAISS (all-MiniLM-L6-v2)** + **Neo4j Knowledge Graph**")

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Retrieval Controls")
    use_vector = st.toggle("Enable FAISS Vector Retrieval", value=True)
    use_kg = st.toggle("Enable Neo4j KG Enrichment", value=True)
    show_sources = st.toggle("Show Retrieved Sources & KG Triples", value=True)
    compare_mode = st.toggle("Side-by-Side Comparison Mode", value=False)
    top_k = st.slider("Top-K Vector Chunks", min_value=1, max_value=8, value=4)

    st.divider()
    st.header("🔄 Data Pipeline")
    if st.button("Scrape TNAU & Rebuild FAISS + Neo4j"):
        with st.spinner("Scraping TNAU Agritech Portal..."):
            scrape_tnau_schemes()
#-----            subprocess.run(["python", "scraper.py"], check=True)

        with st.spinner("Rebuilding Neo4j Knowledge Graph..."):
            build_knowledge_graph(OUTPUT_FILE, clear_existing=True)
        if os.path.exists("faiss_index"):
            shutil.rmtree("faiss_index")
        st.cache_resource.clear()
        st.success("Scraped & rebuilt FAISS + Neo4j successfully!")
        st.rerun()

@st.cache_resource
def get_pipeline():
    if not os.path.exists(OUTPUT_FILE):
        scrape_tnau_schemes()
    return HybridRAGPipeline(OUTPUT_FILE)

try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"Initialization failed: {e}")
    st.stop()

vector_stats = pipeline.get_vector_stats()

with st.sidebar:
    st.divider()
    st.subheader("📊 Active Store Stats")

    if use_vector:
        c1, c2, c3 = st.columns(3)
        c1.metric("FAISS Chunks", vector_stats["total_chunks"])
        c2.metric("Chunk Size", vector_stats["chunk_size"])
        c3.metric("Overlap", vector_stats["chunk_overlap"])

    if use_kg:
        node_count, edge_count = pipeline.get_stats()
        st.metric("Neo4j Entities (Nodes)", node_count)
        st.metric("Neo4j Relationships (Edges)", edge_count)

# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Vanakkam! Ask me anything about Tamil Nadu paddy schemes, subsidies, eligibility rules, or implementing officials.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
if prompt := st.chat_input("Ask about TN paddy schemes (e.g., What subsidies are available for SRI paddy?)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if compare_mode:
            col_rag, col_kg, col_hybrid = st.columns(3)

            with st.spinner("Running Standard RAG, KG-RAG, and Hybrid RAG..."):
                res_rag = pipeline.answer(query=prompt, use_vector=True, use_kg=False, top_k=top_k)
                res_kg = pipeline.answer(query=prompt, use_vector=False, use_kg=True, top_k=top_k)
                res_hybrid = pipeline.answer(query=prompt, use_vector=True, use_kg=True, top_k=top_k)

            with col_rag:
                st.subheader("1️⃣ Standard RAG (FAISS)")
                st.markdown(res_rag["answer"])
                if show_sources:
                    st.caption(f"Chunks used: {len(res_rag['vector_results'])}")

            with col_kg:
                st.subheader("2️⃣ KG-RAG (Neo4j)")
                st.markdown(res_kg["answer"])
                if show_sources:
                    st.caption(f"KG triples used: {len(res_kg['kg_facts'])}")

            with col_hybrid:
                st.subheader("3️⃣ Hybrid RAG (Both)")
                st.markdown(res_hybrid["answer"])
                if show_sources:
                    st.caption(
                        f"Chunks: {len(res_hybrid['vector_results'])} | "
                        f"KG triples: {len(res_hybrid['kg_facts'])}"
                    )

            summary = (
                f"**Side-by-Side Comparison**\n\n"
                f"- **Standard RAG:** {res_rag['answer']}\n"
                f"- **KG-RAG:** {res_kg['answer']}\n"
                f"- **Hybrid RAG:** {res_hybrid['answer']}"
            )
            st.session_state.messages.append({"role": "assistant", "content": summary})

        else:
            if not use_vector and not use_kg:
                st.warning("Please enable at least one retrieval method in the sidebar.")
                st.stop()

            with st.spinner("Retrieving..."):
                result = pipeline.answer(
                    query=prompt,
                    use_vector=use_vector,
                    use_kg=use_kg,
                    top_k=top_k,
                )

            st.caption(f"Executed via: **{result['mode']}**")
            st.markdown(result["answer"])

            if show_sources:
                with st.expander(f"🔍 Inspect Context ({result['mode']})"):
                    if use_vector and use_kg:
                        col1, col2 = st.columns(2)
                    elif use_kg:
                        col1, col2 = st.container(), None
                    else:
                        col1, col2 = None, st.container()

                    if col1 is not None:
                        with col1:
                            st.subheader("Neo4j Knowledge Graph Triples")
                            if result["kg_facts"]:
                                st.markdown(f"**Matched Entities:** {', '.join(map(str, result['matched_nodes'][:10]))}")
                                for fact in result["kg_facts"]:
                                    st.code(fact, language="text")
                            else:
                                st.info("No Neo4j KG triples matched.")

                    if col2 is not None:
                        with col2:
                            st.subheader("FAISS Vector Search Chunks")
                            st.caption(
                                f"Indexed chunks: **{vector_stats['total_chunks']}** | "
                                f"Chunk size: **{vector_stats['chunk_size']}** | "
                                f"Overlap: **{vector_stats['chunk_overlap']}** | "
                                f"Retrieved (top-k): **{len(result['vector_results'])}**"
                            )
                            if result["vector_results"]:
                                for doc, score in result["vector_results"]:
                                    st.markdown(f"**Chunk {doc.metadata.get('chunk_id')}** (Distance: `{score:.3f}`)")
                                    st.caption(doc.page_content[:400] + "...")
                                    st.divider()
                            else:
                                st.info("No FAISS chunks returned.")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"*[{result['mode']}]*\n\n{result['answer']}",
                }
            )