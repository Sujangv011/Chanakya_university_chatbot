# build_faiss.py

import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
from tqdm import tqdm
import os

def update_index():
    print("Checking for index updates...")
    if not os.path.exists("data/combined.csv"):
        print("Error: data/combined.csv not found.")
        return

    df = pd.read_csv("data/combined.csv")
    
    # Target state
    target_chunks = df["content"].astype(str).tolist()
    target_flags = df["exact"].tolist()
    
    # Existing state
    existing_chunks = []
    existing_index = None

    if os.path.exists("chunks.pkl") and os.path.exists("faiss_index.bin"):
        print("Loading existing index...")
        with open("chunks.pkl", "rb") as f:
            existing_chunks = pickle.load(f)
        existing_index = faiss.read_index("faiss_index.bin")
    
    # Identify new items (simple string content check)
    existing_set = set(existing_chunks)
    new_chunks = []
    new_flags = []
    
    for c, f in zip(target_chunks, target_flags):
        if c not in existing_set:
            new_chunks.append(c)
            new_flags.append(f)
            
    if not new_chunks:
        print("✅ No new data found. Index is up to date.")
        return

    print(f"found {len(new_chunks)} new items to add.")
    
    # Embed ONLY the new chunks
    print("Embedding new chunks...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")
    new_emb = embedder.encode(new_chunks, convert_to_numpy=True, show_progress_bar=True).astype("float32")
    faiss.normalize_L2(new_emb)
    
    # Update or Create Index
    if existing_index is None:
        print("Creating NEW index...")
        index = faiss.IndexFlatIP(new_emb.shape[1])
        index.add(new_emb)
        final_chunks = new_chunks
        final_flags = new_flags
    else:
        print("Appending to EXISTING index...")
        existing_index.add(new_emb)
        index = existing_index
        final_chunks = existing_chunks + new_chunks
        final_flags = list(pickle.load(open("flags.pkl", "rb"))) + new_flags 

    # Save everything
    faiss.write_index(index, "faiss_index.bin")
    
    with open("chunks.pkl", "wb") as f:
        pickle.dump(final_chunks, f)
        
    with open("flags.pkl", "wb") as f:
        pickle.dump(final_flags, f)

    print(f"🎉 FAISS index updated. Total items: {index.ntotal}")

if __name__ == "__main__":
    update_index()
