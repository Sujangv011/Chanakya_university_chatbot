# config.py

MODEL_NAME = "meta-llama/Llama-3.2-1B"
ADAPTER_PATH = "llama1b_chanakya_ft/checkpoint-7146"

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L12-v2"

FAISS_INDEX_PATH = "faiss_index.bin"
CHUNKS_PKL_PATH = "chunks.pkl"

TOP_K = 2


HOST = "0.0.0.0"
PORT = 5000
