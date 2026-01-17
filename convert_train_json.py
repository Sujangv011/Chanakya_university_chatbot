import json
import pandas as pd
import os

INPUT_JSONL = "data/chanakya_llama1b_dataset.jsonl"
INPUT_EXCEL = "data/Chanakya_University_Faculty_QA.xlsx"
OUTPUT_FILE = "data/train_qa.json"

qa_list = []

# 1. Process JSONL
if os.path.exists(INPUT_JSONL):
    print(f"📖 Reading {INPUT_JSONL}...")
    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                question = item.get("instruction", "").strip().lower()
                answer = item.get("response", "").strip()

                if question and answer:
                    qa_list.append({
                        "question": question,
                        "answer": answer
                    })
            except json.JSONDecodeError:
                continue
    print(f"   > Loaded {len(qa_list)} pairs from JSONL.")
else:
    print(f"⚠️ {INPUT_JSONL} not found. Skipping.")

# 2. Process Excel
if os.path.exists(INPUT_EXCEL):
    print(f"📖 Reading {INPUT_EXCEL}...")
    try:
        df = pd.read_excel(INPUT_EXCEL)
        
        # Auto-detect columns (case-insensitive)
        q_col = next((c for c in df.columns if "question" in str(c).lower()), None)
        a_col = next((c for c in df.columns if "answer" in str(c).lower()), None)

        if q_col and a_col:
            count = 0
            for _, row in df.iterrows():
                q = str(row[q_col]).strip().lower()
                a = str(row[a_col]).strip()
                
                # Skip empty/NaN
                if q and a and q != "nan" and a != "nan":
                    qa_list.append({
                        "question": q,
                        "answer": a
                    })
                    count += 1
            print(f"   > Loaded {count} pairs from Excel.")
        else:
            print(f"❌ Could not find 'Question'/'Answer' columns. Columns found: {df.columns.tolist()}")

    except Exception as e:
        print(f"❌ Error reading Excel: {e}")
else:
    print(f"⚠️ {INPUT_EXCEL} not found. Skipping.")

# 3. Save
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(qa_list, f, indent=2, ensure_ascii=False)

print(f"✅ {OUTPUT_FILE} created with {len(qa_list)} total Q&A pairs")
