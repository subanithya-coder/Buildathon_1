import json
import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_neo4j import Neo4jGraph
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EXTRACTION_PROMPT = """
You are an expert agricultural knowledge graph extractor.
Read the following text about Tamil Nadu Paddy/Agriculture Schemes and extract factual triples.

Focus specifically on these entity types and relationships:
- Scheme -> HAS_SUBSIDY / PROVIDES_INCENTIVE -> Subsidy/Amount/Item
- Scheme -> HAS_ELIGIBILITY -> Eligibility Rule / Target Farmer
- Scheme -> IMPLEMENTED_BY -> Official / Department (e.g., ADA, AO, Commissioner of Agriculture)
- Scheme -> HAS_COMPONENT / COVERS -> Component / Crop / Activity
- Scheme -> REQUIRES_DOCUMENT -> Document

Return ONLY a valid JSON array of objects with keys: "source", "relation", "target", "source_type", "target_type".
Keep entity names concise and normalized. Do not include markdown fences.

Text:
{text}
"""

def sanitize_identifier(name: str, fallback: str = "RELATED_TO") -> str:
    """Sanitize strings for Neo4j labels and relationship types."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().upper())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned if cleaned else fallback

def get_neo4j_graph() -> Neo4jGraph:
    database = os.getenv("NEO4J_DATABASE") or None
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        database=database,
    )

def build_knowledge_graph(md_path: str = "tnau_paddy_schemes.md", clear_existing: bool = True) -> Neo4jGraph:
    if not os.path.exists(md_path):
        raise FileNotFoundError(f"{md_path} not found. Run scraper.py first.")

    with open(md_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=250)
    chunks = splitter.split_text(raw_text)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    graph = get_neo4j_graph()

    if clear_existing:
        graph.query("MATCH (n) DETACH DELETE n")
        print("Cleared existing Neo4j graph data.")

    total_triples = 0
    for i, chunk in enumerate(chunks):
        try:
            resp = llm.invoke(EXTRACTION_PROMPT.format(text=chunk))
            content = resp.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            triples = json.loads(content)

            for t in triples:
                src = str(t.get("source", "")).strip()
                tgt = str(t.get("target", "")).strip()
                rel = sanitize_identifier(str(t.get("relation", "RELATED_TO")), "RELATED_TO")
                src_type = sanitize_identifier(str(t.get("source_type", "Entity")), "Entity")
                tgt_type = sanitize_identifier(str(t.get("target_type", "Entity")), "Entity")

                if src and tgt:
                    cypher = (
                        f"MERGE (a:`{src_type}` {{name: $src}}) "
                        f"MERGE (b:`{tgt_type}` {{name: $tgt}}) "
                        f"MERGE (a)-[:`{rel}`]->(b)"
                    )
                    graph.query(cypher, params={"src": src, "tgt": tgt})
                    total_triples += 1
            print(f"Processed KG chunk {i+1}/{len(chunks)}")
        except Exception as e:
            print(f"Skipping chunk {i+1} due to error: {e}")

    print(f"Neo4j Knowledge Graph build complete. Inserted/merged ~{total_triples} triples.")
    return graph

def get_graph_stats(graph: Neo4jGraph) -> tuple[int, int]:
    nodes = graph.query("MATCH (n) RETURN count(n) AS count")[0]["count"]
    edges = graph.query("MATCH ()-[r]->() RETURN count(r) AS count")[0]["count"]
    return nodes, edges

if __name__ == "__main__":
    build_knowledge_graph()