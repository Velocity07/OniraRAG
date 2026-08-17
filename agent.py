import os
from typing import List, TypedDict

import pandas as pd
from flashrank import Ranker, RerankRequest
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

# ==========================================
# 1. STORAGE & LOCAL RE-RANKER SETUP
# ==========================================
DATA_DIR = "./data"
DB_DIR = "./chroma_db"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir="./opt")


def init_knowledge_base():
    """Initializes ChromaDB and BM25 safely without heavy startup processing."""
    # 1. Load persisted ChromaDB
    if os.path.exists(DB_DIR) and len(os.listdir(DB_DIR)) > 0:
        v_store = Chroma(persist_directory=DB_DIR,
                         embedding_function=embeddings)
    else:
        # Initial empty bootstrap
        bootstrap_doc = [
            Document(
                page_content="OniraRAG System Architecture: Fully local, air-gapped agentic retrieval mesh.",
                metadata={"source": "system"}
            )
        ]
        v_store = Chroma.from_documents(
            documents=bootstrap_doc, embedding=embeddings, persist_directory=DB_DIR)

    # 2. Build lightweight BM25 from existing text files only (no heavy vision loop on boot)
    docs = []
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            p = os.path.join(root, f)
            try:
                if f.endswith((".txt", ".md")):
                    docs.extend(TextLoader(p, encoding="utf-8").load())
                elif f.endswith(".csv"):
                    docs.extend(CSVLoader(p, encoding="utf-8").load())
            except Exception:
                pass

    if not docs:
        docs = [Document(page_content="Knowledge base active. Upload documents to index context.", metadata={
                         "source": "init"})]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(docs)
    bm25 = BM25Retriever.from_documents(splits)
    bm25.k = 5

    return v_store, bm25


vector_store, bm25_retriever = init_knowledge_base()

# ==========================================
# 2. STATE DEFINITIONS & MODELS
# ==========================================


class AgentState(TypedDict):
    question: str
    documents: List[str]
    generation: str
    is_relevant: str
    retry_count: int
    source_type: str


llm = ChatOllama(model="qwen2.5:1.5b")

try:
    from langchain_community.tools import DuckDuckGoSearchRun
    web_search_tool = DuckDuckGoSearchRun()
except Exception:
    web_search_tool = None

# ==========================================
# 3. GRAPH NODES
# ==========================================


def retrieve_data(state: AgentState):
    query = state["question"]

    dense_docs = vector_store.similarity_search(query, k=5)
    sparse_docs = bm25_retriever.invoke(query)

    candidates = []
    seen = set()
    for doc in (dense_docs + sparse_docs):
        content = doc.page_content.strip()
        if content not in seen:
            candidates.append({"text": content})
            seen.add(content)

    if candidates:
        rerank_req = RerankRequest(query=query, passages=candidates)
        reranked_results = ranker.rerank(rerank_req)
        top_passages = [res["text"] for res in reranked_results[:3]]
    else:
        top_passages = []

    return {
        "documents": top_passages,
        "retry_count": state.get("retry_count", 0),
        "source_type": "local_hybrid"
    }


def grade_documents(state: AgentState):
    question = state["question"]
    docs = state.get("documents", [])

    if not docs:
        return {"is_relevant": "no"}

    combined_context = "\n---\n".join(docs[:2])
    prompt = (
        f"Evaluate if the following context contains helpful facts to answer the question.\n"
        f"Question: {question}\n"
        f"Context: {combined_context}\n"
        f"Respond ONLY with 'yes' if relevant, or 'no' if completely irrelevant."
    )
    response = llm.invoke(prompt)
    return {"is_relevant": "yes" if "yes" in response.content.lower() else "no"}


def rewrite_query(state: AgentState):
    question = state["question"]
    prompt = (
        f"Rephrase this inquiry into a precise, keyword-rich search query:\n"
        f"Question: {question}\n"
        f"Return ONLY the rewritten query text."
    )
    response = llm.invoke(prompt)
    return {
        "question": response.content.strip().replace('"', '').replace("'", ""),
        "retry_count": state["retry_count"] + 1
    }


def perform_web_search(state: AgentState):
    query = state["question"]
    if web_search_tool is None:
        return {
            "documents": ["Web search tool unavailable."],
            "source_type": "fallback",
            "is_relevant": "no"
        }
    try:
        try:
            search_results = web_search_tool.invoke(query)
        except AttributeError:
            search_results = web_search_tool.run(query)

        return {
            "documents": [str(search_results)],
            "source_type": "web_search",
            "is_relevant": "yes"
        }
    except Exception as e:
        return {
            "documents": [f"Web search error: {str(e)}"],
            "source_type": "fallback",
            "is_relevant": "no"
        }


def generate_answer(state: AgentState):
    context = "\n\n".join(state.get("documents", []))
    source_label = (
        "Local Knowledge Base (Hybrid + Re-Ranked)"
        if "local" in state.get("source_type", "")
        else "Live Web Search"
    )

    prompt = (
        f"You are an enterprise AI assistant. Answer the question comprehensively using ONLY this context ({source_label}):\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['question']}\n\n"
        f"Answer:"
    )
    response = llm.invoke(prompt)
    return {"generation": response.content}


def stream_answer_generator(state: AgentState):
    context = "\n\n".join(state.get("documents", []))
    source_label = (
        "Local Knowledge Base (Hybrid + Re-Ranked)"
        if "local" in state.get("source_type", "")
        else "Live Web Search"
    )

    prompt = (
        f"You are an enterprise AI assistant. Answer the question comprehensively using ONLY this context ({source_label}):\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['question']}\n\n"
        f"Answer:"
    )

    for chunk in llm.stream(prompt):
        yield chunk.content

# ==========================================
# 4. ROUTING & GRAPH COMPILATION
# ==========================================


def route_decision(state: AgentState):
    if state["is_relevant"] == "yes":
        return "generate_answer"
    if state["retry_count"] < 1:
        return "rewrite_query"
    return "perform_web_search"


workflow = StateGraph(AgentState)

workflow.add_node("retrieve_data", retrieve_data)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("perform_web_search", perform_web_search)
workflow.add_node("generate_answer", generate_answer)

workflow.add_edge(START, "retrieve_data")
workflow.add_edge("retrieve_data", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    route_decision,
    {
        "generate_answer": "generate_answer",
        "rewrite_query": "rewrite_query",
        "perform_web_search": "perform_web_search",
    }
)

workflow.add_edge("rewrite_query", "retrieve_data")
workflow.add_edge("perform_web_search", "generate_answer")
workflow.add_edge("generate_answer", END)

app = workflow.compile()
