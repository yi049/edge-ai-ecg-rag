"""
rag_query.py — RAG CLI interface

Usage:
    python rag_query.py
    python rag_query.py --query "your question"
    python rag_query.py --query "..." --top-k 5 --model gpt-oss-20b

Pipeline:
    user query
        → embed_query
        → retrieve_chunks
        → build_prompt
        → call_llm
        → response + sources
"""

import os
import sys
import argparse
from typing import List, Dict, Any

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import litellm
from sentence_transformers import CrossEncoder

load_dotenv()

litellm.request_timeout = 180

# LiteLLM config
API_KEY = os.getenv("LITELLM_API_KEY")
BASE_URL = os.getenv("LITELLM_BASE_URL")

if API_KEY:
    litellm.api_key = API_KEY
if BASE_URL:
    litellm.api_base = BASE_URL

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "rag_collection"

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "paraphrase-multilingual-MiniLM-L12-v2"
)

DEFAULT_TOP_K = 5
DEFAULT_MODEL = "openai/gpt-oss:20b"
MAX_HISTORY_TURNS = 3

SYSTEM_PROMPT = """
You are an expert assistant in Edge AI for ECG signal analysis.

CRITICAL RULES:
1. You MUST only use the provided context.
2. If the answer is not in context, say "Insufficient information in knowledge base."
3. You MUST cite sources in format:
   [Source: filename | chunk_id]
4. Do NOT fabricate information.
5. Keep answers structured (bullet points preferred).
6. Answer in Traditional Chinese.
"""


def load_embedding_model():
    print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    return SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder="./models")

def embed_query(query: str, model):
    return model.encode(query, normalize_embeddings=True).tolist()

def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        col = client.get_collection(name=COLLECTION_NAME)
        print(f"[INFO] Connected to DB | chunks={col.count()}")
        return col
    except Exception:
        print("[ERROR] Collection not found. Run data_update.py --rebuild")
        sys.exit(1)


_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        print("[INFO] Loading reranker...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

def retrieve_chunks(query, query_vec, collection, top_k):

    where_filter = None

    if "quantization" in query.lower() or "compression" in query.lower():
        where_filter = {"doc_type": "engineering"}
    elif "ecg" in query.lower() or "signal" in query.lower():
        where_filter = {"doc_type": "medical"}

    res = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k * 3,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "chunk_id": meta.get("chunk_id", -1),
            "distance": dist,
        })

    # 🔥 reranker
    reranker = get_reranker()
    pairs = [(query, c["text"]) for c in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


def build_prompt(query, chunks, history):

    context = "\n\n".join([
        f"[Source: {c['source']} | chunk {c['chunk_id']}]\n{c['text']}"
        for c in chunks
    ])

    user_prompt = f"""
Context:
{context}

---------------------

Question:
{query}

請務必使用 context 回答，並標註來源。
"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    return messages

litellm.set_verbose = True

def call_llm(messages, model):
    # return "[MOCK RESPONSE] LLM not configured."
    try:
        resp = litellm.completion(
            model=model,
            messages=messages
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"[ERROR] LLM call failed: {e}"

def format_sources(chunks):
    lines = ["\nSources:"]
    for i, c in enumerate(chunks, 1):
        lines.append(
            f"[{i}] {c['source']} | chunk {c['chunk_id']} | dist={c['distance']:.4f}"
        )
    return "\n".join(lines)

def update_history(history, query, response):
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": response})
    return history[-MAX_HISTORY_TURNS * 2:]

def rag_query(query, model, embed_model, collection, history, top_k):

    if not query.strip():
        return "Empty query", []

    q_vec = embed_query(query, embed_model)
    chunks = retrieve_chunks(query, q_vec, collection, top_k)

    if not chunks:
        return "No relevant context found.", []

    messages = build_prompt(query, chunks, history)
    response = call_llm(messages, model)

    return response, chunks

def interactive(embed_model, collection, top_k, model):
    history = []

    while True:
        try:
            q = input("\nQuestion (exit/clear): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if q in ["exit", "quit"]:
            break
        if q == "clear":
            history = []
            print("[INFO] history cleared")
            continue

        resp, chunks = rag_query(q, model, embed_model, collection, history, top_k)

        print("\n" + resp)
        print(format_sources(chunks))

        history = update_history(history, q, resp)


def single(embed_model, collection, top_k, model, query):
    resp, chunks = rag_query(query, model, embed_model, collection, [], top_k)

    print("\n" + resp)
    print(format_sources(chunks))

# ------------------------
# Main
# ------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()

    embed_model = load_embedding_model()
    collection = load_collection()

    if args.query:
        single(embed_model, collection, args.top_k, args.model, args.query)
    else:
        interactive(embed_model, collection, args.top_k, args.model)


if __name__ == "__main__":
    main()