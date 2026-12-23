import json
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

for name in ["OPENAI_API_KEY", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"]:
    if not os.getenv(name):
        raise ValueError(f"Missing {name} in .env")


class SchemeTriple(BaseModel):
    head: str
    head_type: str       # Department, Scheme
    relation: str        # OFFERS, TARGETS, PROVIDES, REQUIRES, MENTIONS_AMOUNT
    tail: str
    tail_type: str       # Scheme, Audience, Benefit, Document
    summary: str = ""


class SchemeGraphExtraction(BaseModel):
    triples: list[SchemeTriple]


def clean_rel(rel: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", rel.strip().upper())
    return cleaned or "RELATED_TO"


def main():
    with open("schemes_raw.json", "r", encoding="utf-8") as f:
        raw = json.load(f)

    text_data = raw.get("fallback_text", "")
    # Trim navbar noise before "Agriculture - Farmers Welfare Department" if present
    marker = "Agriculture - Farmers Welfare Department"
    if marker in text_data:
        text_data = text_data[text_data.index(marker):]

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=OPENAI_API_KEY,
    ).with_structured_output(SchemeGraphExtraction)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract concise knowledge graph triples from this Tamil Nadu government scheme text. "
            "Use relations like OFFERS, TARGETS, PROVIDES, REQUIRES, MENTIONS_AMOUNT. "
            "Ignore navigation/accessibility menu items."
        ),
        ("human", "{text}"),
    ])

    result: SchemeGraphExtraction = (prompt | llm).invoke({"text": text_data[:12000]})
    print(f"Extracted {len(result.triples)} triples.")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        with driver.session() as session:
            for t in result.triples:
                head = t.head.strip()
                tail = t.tail.strip()
                if not head or not tail:
                    continue

                cypher = """
                    MERGE (h:SchemeEntity {name: $head})
                    SET h.type = $head_type
                    MERGE (t:SchemeEntity {name: $tail})
                    SET t.type = $tail_type
                    MERGE (h)-[r:RELATED_TO {relation: $relation}]->(t)
                    SET r.summary = CASE WHEN $summary <> '' THEN $summary ELSE r.summary END
                """
                session.run(
                    cypher,
                    head=head,
                    head_type=t.head_type.strip() or "Entity",
                    tail=tail,
                    tail_type=t.tail_type.strip() or "Entity",
                    relation=clean_rel(t.relation),
                    summary=t.summary.strip(),
                )
        print("Pushed triples to Neo4j Aura DB!")
    finally:
        driver.close()


if __name__ == "__main__":
    main()

