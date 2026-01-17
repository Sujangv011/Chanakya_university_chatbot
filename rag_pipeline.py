# rag_pipeline.py

import os
import json
import pickle
import faiss
import re
from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer

from fast_lookup import get_exact_answer
from model import generate_answer
from config import TOP_K

# ---------------- LOAD FAISS & DATA ----------------

index = None
chunks = []
flags = []

def load_data():
    global index, chunks, flags
    print("Loading FAISS index and chunks...")
    index = faiss.read_index("faiss_index.bin")
    
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
        
    with open("flags.pkl", "rb") as f:
        flags = pickle.load(f)
    print("Data loaded successfully.")

# Initial load
load_data()

def reload_data():
    load_data()
    # Re-initialize lookup tables if needed (chunk_lookup depends on chunks)
    global chunk_lookup
    chunk_lookup = {
        normalize_q(chunk): clean_answer(chunk)
        for chunk in chunks
    }
    print("RAG pipeline reloaded.")

# ---------------- LOAD TRAINING QA (OPTIONAL FAST MATCH) ----------------

train_qa_path = os.path.join("data", "train_qa.json")
if os.path.exists(train_qa_path):
    with open(train_qa_path, "r", encoding="utf-8") as f:
        train_qa = json.load(f)
else:
    train_qa = []

# ---------------- EMBEDDING MODEL ----------------

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")

# ---------------- HELPERS ----------------

def normalize_q(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def clean_answer(text: str) -> str:
    text = re.sub(r"::[A-Z0-9_]+\s*", "", text)
    text = re.sub(r"question\s*:\s*.*?answer\s*:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"answer\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"q\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"a\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[^?]+\?\s*", "", text)
    return text.strip()


def retrieve_ids(query: str):
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    distances, ids = index.search(q_emb, TOP_K)
    return distances[0], ids[0]

# ---------------- FAST LOOKUP TABLES ----------------

train_qa_map = {
    normalize_q(item["question"]): item["answer"]
    for item in train_qa
    if item.get("question") and item.get("answer")
}

chunk_lookup = {
    normalize_q(chunk): clean_answer(chunk)
    for chunk in chunks
}

# ---------------- MAIN ANSWER FUNCTION ----------------

def answer_query(user_query: str) -> str:
    nq = normalize_q(user_query)
    nq_clean = nq.replace("who is ", "").strip()

    # 1. FASTEST: Exact lookup from CSV (instant)
    exact = get_exact_answer(user_query)
    if exact:
        return exact.strip()

    # 2. FAST: Training QA (Exact match only)
    # We now rely on FAISS (Step 4) for semantic/fuzzy retrieval.
    if nq in train_qa_map:
        print(f"[FAST] Exact QA match for: {nq}")
        return train_qa_map[nq].strip()

    # 3. FAST: Keyword match from chunks - DISABLED
    #for key, ans in chunk_lookup.items():
         #if nq_clean and nq_clean in key:
          #return ans

    # 4. FAISS semantic retrieval
    distances, ids = retrieve_ids(nq)

    # Low confidence → safe fallback
    if max(distances) < 0.55:  # Increased threshold for stricter relevance
        return "I apologize, but I don't have that specific information in my database. Please refer to our official website for more details: https://chanakyauniversity.edu.in/"

    # 5. Prefer curated / flagged chunks
    for idx in ids:
        if idx < len(flags) and flags[idx]:
            return clean_answer(chunks[idx])

    # 6. LAST RESORT: LLM (rare)
    context = "\n".join(chunks[i] for i in ids if i < len(chunks))
    if len(context.strip()) < 30:
         return "I apologize, but I don't have that specific information in my database. Please refer to our official website for more details: https://chanakyauniversity.edu.in/"

    prompt = f"""
Context:
{context}

Question:
{user_query}

Instructions:
Answer the question based on the context above.
If the context does not contain the answer, do NOT make up information. instead say: "I apologize, but I don't have that specific information in my database. Please refer to our official website for more details: https://chanakyauniversity.edu.in/"
Provide a helpful and complete answer. Do not be overly brief if the user asks for a process or details.
"""

    return generate_answer(prompt).strip()
