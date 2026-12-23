import os
import re
import tempfile
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pyvis.network import Network
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ─────────────────────────────────────────────────
# 1. Page Config
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="TN Schemes KG-RAG Studio",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────
# 2. Custom Design System (Navy + Sky Blue + Gold)
# ─────────────────────────────────────────────────
st.markdown("""
<style>
    /* Global Dark Navy Canvas */
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }

    /* Hero Header Card */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        border: 1px solid #2563EB;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        background-color: #22C55E;
        border-radius: 50%;
        margin-right: 6px;
        box-shadow: 0 0 8px #22C55E;
    }

    /* KPI Stat Cards */
    .kpi-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        text-align: center;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #38BDF8;
        margin: 0;
        line-height: 1.2;
    }
    .kpi-value-gold {
        font-size: 1.7rem;
        font-weight: 700;
        color: #FACC15;
        margin: 0;
        line-height: 1.2;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }

    /* Legend Pills */
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 14px;
    }
    .legend-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.82rem;
        color: #E2E8F0;
    }
    .dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        color: #CBD5E1;
        padding: 8px 18px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563EB !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }

    /* Chat Bubble Polish */
    .stChatMessage {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1E293B;
        color: #E2E8F0;
        border: 1px solid #334155;
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        border-color: #38BDF8;
        color: #38BDF8;
        background-color: #0F172A;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# 3. Cached Backend Resources
# ─────────────────────────────────────────────────
@st.cache_resource
def get_driver():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    driver.verify_connectivity()
    return driver


@st.cache_resource
def get_rag_chain():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert Tamil Nadu Government Schemes assistant. "
            "Answer clearly, concisely, and strictly using the Neo4j Knowledge Graph facts provided below. "
            "If the facts do not contain the answer, state that it cannot be verified from the current graph.\n\n"
            "Graph Facts:\n{context}"
        ),
        ("human", "{question}"),
    ])
    return prompt | llm | StrOutputParser()


# ─────────────────────────────────────────────────
# 4. Data & Graph Functions
# ─────────────────────────────────────────────────
def get_graph_stats(driver):
    with driver.session() as session:
        nodes = session.run("MATCH (n:SchemeEntity) RETURN count(n) AS c").single()["c"]
        edges = session.run("MATCH (:SchemeEntity)-[r:RELATED_TO]->(:SchemeEntity) RETURN count(r) AS c").single()["c"]
        rel_types = session.run(
            "MATCH (:SchemeEntity)-[r:RELATED_TO]->(:SchemeEntity) RETURN count(DISTINCT r.relation) AS c"
        ).single()["c"]
    return nodes, edges, rel_types


def fetch_all_edges_df(driver) -> pd.DataFrame:
    with driver.session() as session:
        records = session.run("""
            MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
            RETURN h.name AS Source,
                   h.type AS Source_Type,
                   r.relation AS Relation,
                   t.name AS Target,
                   t.type AS Target_Type,
                   coalesce(r.summary, '') AS Summary
            ORDER BY Source
        """)
        rows = [dict(rec) for rec in records]
    return pd.DataFrame(rows)


def search_scheme_graph(driver, user_query: str) -> list[str]:
    stop_words = {
        "what", "is", "are", "who", "for", "which", "the", "a", "an",
        "how", "to", "of", "in", "and", "or", "tell", "me", "about",
        "scheme", "schemes", "list", "show", "give", "available"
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

        if not facts:
            fallback = """
                MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
                RETURN h.name AS head, r.relation AS relation, t.name AS tail, r.summary AS summary
                LIMIT 20
            """
            for rec in session.run(fallback):
                line = f"{rec['head']} --[{rec['relation']}]--> {rec['tail']}"
                if rec["summary"]:
                    line += f" ({rec['summary']})"
                facts.append(line)

    return facts


def render_interactive_graph(driver, keyword: str = "", limit: int = 50):
    net = Network(
        height="560px",
        width="100%",
        directed=True,
        bgcolor="#0F172A",
        font_color="#E2E8F0",
    )
    net.force_atlas_2based(gravity=-45, central_gravity=0.01, spring_length=130)

    color_map = {
        "Department": "#FACC15",  # Gold
        "Scheme": "#38BDF8",      # Sky Blue
        "Audience": "#4ADE80",    # Emerald
        "Benefit": "#FB7185",     # Rose
        "Document": "#C084FC",    # Purple
    }

    with driver.session() as session:
        if keyword.strip():
            cypher = """
                MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
                WHERE toLower(h.name) CONTAINS toLower($kw)
                   OR toLower(t.name) CONTAINS toLower($kw)
                   OR toLower(r.relation) CONTAINS toLower($kw)
                RETURN h.name AS h_name, h.type AS h_type,
                       r.relation AS rel, r.summary AS summary,
                       t.name AS t_name, t.type AS t_type
                LIMIT $limit
            """
            records = session.run(cypher, kw=keyword.strip(), limit=limit)
        else:
            cypher = """
                MATCH (h:SchemeEntity)-[r:RELATED_TO]->(t:SchemeEntity)
                RETURN h.name AS h_name, h.type AS h_type,
                       r.relation AS rel, r.summary AS summary,
                       t.name AS t_name, t.type AS t_type
                LIMIT $limit
            """
            records = session.run(cypher, limit=limit)

        added_nodes = set()
        edge_count = 0
        for rec in records:
            edge_count += 1
            for name, ntype in [(rec["h_name"], rec["h_type"]), (rec["t_name"], rec["t_type"])]:
                if name not in added_nodes:
                    color = color_map.get(ntype, "#60A5FA")
                    net.add_node(
                        name,
                        label=name,
                        title=f"Entity: {name}\nType: {ntype}",
                        color={"background": color, "border": "#0F172A"},
                        size=22 if ntype == "Department" else 16,
                    )
                    added_nodes.add(name)

            net.add_edge(
                rec["h_name"],
                rec["t_name"],
                label=rec["rel"],
                title=rec["summary"] or rec["rel"],
                color="#475569",
                font={"size": 10, "color": "#94A3B8", "strokeWidth": 0},
            )

    if edge_count == 0:
        st.info("No matching relationships found for that filter. Try clearing the search box.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        with open(tmp.name, "r", encoding="utf-8") as f:
            html_content = f.read()
    os.remove(tmp.name)
    components.html(html_content, height=580, scrolling=True)


# ─────────────────────────────────────────────────
# 5. Connect & Render Header
# ─────────────────────────────────────────────────
try:
    driver = get_driver()
    chain = get_rag_chain()
    node_count, edge_count, rel_type_count = get_graph_stats(driver)
except Exception as e:
    st.error(f"Connection Error: {e}")
    st.stop()

st.markdown("""
<div class="hero-card">
    <div class="hero-badge"><span class="status-dot"></span>NEO4J AURA • LANGCHAIN • GPT-4O-MINI</div>
    <h1 class="hero-title">Tamil Nadu Schemes — KG-RAG Studio</h1>
    <p class="hero-subtitle">Interactive Knowledge Graph Explorer & Grounded AI Assistant with real-time citation provenance.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# 6. Sidebar Control Center
# ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Graph Telemetry")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="kpi-card"><p class="kpi-value">{node_count}</p><div class="kpi-label">Entities</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><p class="kpi-value-gold">{edge_count}</p><div class="kpi-label">Relations</div></div>', unsafe_allow_html=True)

    st.markdown(f'<div class="kpi-card"><p class="kpi-value">{rel_type_count}</p><div class="kpi-label">Unique Relation Types</div></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### ⚡ Quick Prompts")
    sample_qs = [
        "Which scheme is available for youngsters?",
        "Which schemes are available for farmers?",
        "What does the Agriculture department offer?",
        "Tell me about seeds schemes.",
    ]
    clicked_sample = None
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            clicked_sample = q

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────────────
# 7. Main Tabs
# ─────────────────────────────────────────────────
tab_chat, tab_graph, tab_table = st.tabs([
    "💬 AI Assistant",
    "🌐 Interactive Graph",
    "📊 Knowledge Matrix",
])

# --- TAB 1: Chat ---
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Vanakkam! Ask anything about the Tamil Nadu government schemes indexed in Neo4j. Every response is strictly grounded in retrieved graph triples.",
                "facts": [],
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("facts"):
                with st.expander(f"🔎 View Provenance ({len(msg['facts'])} graph facts)"):
                    for f in msg["facts"]:
                        st.code(f, language="text")

    user_prompt = st.chat_input("Ask about schemes, eligibility, departments, or benefits...")
    active_query = clicked_sample or user_prompt

    if active_query:
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner("Querying Neo4j Knowledge Graph..."):
                facts = search_scheme_graph(driver, active_query)
                context = "\n".join(facts) if facts else "(No matching graph facts)"
                answer = chain.invoke({"context": context, "question": active_query})
                st.markdown(answer)
                with st.expander(f"🔎 View Provenance ({len(facts)} graph facts)"):
                    for f in facts:
                        st.code(f, language="text")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "facts": facts,
        })

# --- TAB 2: Graph Explorer ---
with tab_graph:
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        graph_filter = st.text_input(
            "Filter neighborhood by entity or keyword",
            placeholder="e.g., farmers, seeds, UYEGP, Agriculture...",
        )
    with col_f2:
        edge_limit = st.slider("Max relationships", min_value=10, max_value=120, value=50, step=10)

    st.markdown("""
    <div class="legend-row">
        <span class="legend-pill"><span class="dot" style="background:#FACC15;"></span>Department</span>
        <span class="legend-pill"><span class="dot" style="background:#38BDF8;"></span>Scheme</span>
        <span class="legend-pill"><span class="dot" style="background:#4ADE80;"></span>Audience</span>
        <span class="legend-pill"><span class="dot" style="background:#FB7185;"></span>Benefit</span>
        <span class="legend-pill"><span class="dot" style="background:#C084FC;"></span>Document</span>
    </div>
    """, unsafe_allow_html=True)

    render_interactive_graph(driver, keyword=graph_filter, limit=edge_limit)

# --- TAB 3: Knowledge Matrix Table ---
with tab_table:
    st.markdown("#### Complete Edge & Provenance Table")
    df = fetch_all_edges_df(driver)
    if df.empty:
        st.warning("No relationships found in Neo4j.")
    else:
        search_tbl = st.text_input("Search table", placeholder="Filter by Source, Relation, or Target...")
        if search_tbl.strip():
            mask = df.apply(lambda row: search_tbl.lower() in str(row).lower(), axis=1)
            df_view = df[mask]
        else:
            df_view = df

        st.dataframe(df_view, use_container_width=True, height=460)
        csv_bytes = df_view.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Filtered Edges (CSV)",
            data=csv_bytes,
            file_name="tn_schemes_kg_edges.csv",
            mime="text/csv",
        )
