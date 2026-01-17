# fast_lookup.py

import os
import pandas as pd
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "combined.csv")

try:
    df = pd.read_csv(DATA_PATH)
except pd.errors.EmptyDataError:
    df = pd.DataFrame(columns=["content", "source", "exact"])

def normalize(text: str):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())

QA_MAP = {}

for _, row in df.iterrows():
    content = str(row["content"])
    exact = bool(row["exact"])

    # Use ONLY exact=True rows for fast lookup
    if not exact:
        continue

    # Extract question and answer from content
    q_match = re.search(r"Q:\s*(.*?)\nA:", content, re.DOTALL | re.IGNORECASE)
    a_match = re.search(r"A:\s*(.*)", content, re.DOTALL | re.IGNORECASE)

    if not q_match or not a_match:
        continue

    question = normalize(q_match.group(1))
    answer = a_match.group(1).strip()

    QA_MAP[question] = answer

def get_exact_answer(query: str):
    return QA_MAP.get(normalize(query))
