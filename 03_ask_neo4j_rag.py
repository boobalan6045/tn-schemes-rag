import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")


def search_scheme_graph(driver, user_query: str) -> list[str]:
    stop_words = {
        "what", "is", "are", "who", "for", "which", "the", "a", "an",
        "how", "to", "of", "in", "and", "or", "tell", "me", "about",
        "scheme", "schemes", "list", "show", "give"
    }
    words = re.findall(r"\w+", user_query.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 2] or words[:3]

    facts = []
    seen = set()

    with driver.session() as session:
        for kw in keywords[:6]:
            cypher = """
                MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
                WHERE toLower(h.name) CONTAINS toLower($kw)
                   OR toLower(t.name) CONTAINS toLower($kw)
                   OR toLower(r.relation) CONTAINS toLower($kw)
                RETURN h.name AS head, r.relation AS relation, t.name AS tail, r.summary AS summary
                LIMIT 25
            """
            for rec in session.run(cypher, kw=kw):
                line = f"{rec['head']} --[{rec['relation']}]--> {rec['tail']}"
                if rec["summary"]:
                    line += f" ({rec['summary']})"
                if line not in seen:
                    seen.add(line)
                    facts.append(line)

        # Fallback: if user asks a broad question and keyword search returns empty, show sample facts
        if not facts:
            fallback_cypher = """
                MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
                RETURN h.name AS head, r.relation AS relation, t.name AS tail, r.summary AS summary
                LIMIT 20
            """
            for rec in session.run(fallback_cypher):
                line = f"{rec['head']} --[{rec['relation']}]--> {rec['tail']}"
                if rec["summary"]:
                    line += f" ({rec['summary']})"
                facts.append(line)

    return facts


def create_rag_chain():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=OPENAI_API_KEY,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer ONLY using the Neo4j Knowledge Graph facts below about Tamil Nadu schemes. "
            "If the facts do not contain the answer, say you cannot verify it from the graph.\n\n"
            "Graph Facts:\n{context}"
        ),
        ("human", "{question}"),
    ])

    return prompt | llm | StrOutputParser()


def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        chain = create_rag_chain()
        print("Connected to Neo4j Aura DB! Ask questions about TN schemes (type 'quit' to exit).")

        while True:
            q = input("\nYou: ").strip()
            if not q:
                continue
            if q.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            facts = search_scheme_graph(driver, q)
            print(f"  [Graph Search] {len(facts)} facts found")
            context = "\n".join(facts) if facts else "(No matching graph facts)"
            answer = chain.invoke({"context": context, "question": q})
            print(f"\nAssistant: {answer}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
