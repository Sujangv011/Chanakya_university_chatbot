import pandas as pd
import json
import os
import glob

def normalize_text(text):
    return str(text).strip()

def merge_all_data(upload_dir=None):
    if upload_dir is None:
        upload_dir = os.path.join(os.getcwd(), "data", "uploads")
        
    combined_data = [] # List of dicts: {'question': ..., 'answer': ..., 'source': ...}

    # 1. Load chanakya_llama1b_dataset.jsonl
    jsonl_path = os.path.join("data", "chanakya_llama1b_dataset.jsonl")
    if os.path.exists(jsonl_path):
        print(f"Loading {jsonl_path}...")
        try:
            line_count = 0
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_count += 1
                    try:
                        item = json.loads(line)
                        q = normalize_text(item.get("instruction", ""))
                        a = normalize_text(item.get("output", ""))
                        if not a: a = normalize_text(item.get("response", ""))
                        if not q: q = normalize_text(item.get("question", ""))
                        if not a: a = normalize_text(item.get("answer", ""))
                        
                        if q and a:
                            combined_data.append({"question": q, "answer": a, "source": "chanakya_llama1b_dataset.jsonl"})
                    except json.JSONDecodeError:
                        pass
            print(f"Loaded {line_count} lines from existing JSONL.")
        except Exception as e:
            print(f"Error loading JSONL: {e}")

    # 2. Load Chanakya_University_Faculty_QA.xlsx
    excel1_path = os.path.join("data", "Chanakya_University_Faculty_QA.xlsx")
    if os.path.exists(excel1_path):
        print(f"Loading {excel1_path}...")
        try:
            df1 = pd.read_excel(excel1_path)
            # Columns are Question, Answer
            count = 0
            for _, row in df1.iterrows():
                q = normalize_text(row.get("Question", ""))
                a = normalize_text(row.get("Answer", ""))
                if q and a and q != "nan" and a != "nan":
                    combined_data.append({"question": q, "answer": a, "source": "Chanakya_University_Faculty_QA.xlsx"})
                    count += 1
            print(f"Loaded {count} items from Faculty QA.")
        except Exception as e:
            print(f"Error loading Faculty QA Excel: {e}")

    # 3. Load ChanakyaData1.xlsx
    excel2_path = os.path.join("data", "ChanakyaData1.xlsx")
    if os.path.exists(excel2_path):
        print(f"Loading {excel2_path}...")
        try:
            df2 = pd.read_excel(excel2_path)
            # Columns are Question, Answer
            count = 0
            for _, row in df2.iterrows():
                q = normalize_text(row.get("Question", ""))
                a = normalize_text(row.get("Answer", ""))
                if q and a and q != "nan" and a != "nan":
                    combined_data.append({"question": q, "answer": a, "source": "ChanakyaData1.xlsx"})
                    count += 1
            print(f"Loaded {count} items from ChanakyaData1.")
        except Exception as e:
            print(f"Error loading ChanakyaData1 Excel: {e}")

    # 4. 🆕 SCAN UPLOADS EXCEL/CSV/JSON
    if os.path.exists(upload_dir):
        print(f"Scanning uploads in {upload_dir}...")
        files = glob.glob(os.path.join(upload_dir, "*"))
        for fpath in files:
            fname = os.path.basename(fpath)
            print(f"Processing uploaded file: {fname}")
            try:
                # Excel
                if fname.lower().endswith((".xlsx", ".xls")):
                    df = pd.read_excel(fpath)
                    print(f"  Columns found: {df.columns.tolist()}")
                    
                    # Normalize columns (strip whitespace, lower case)
                    df.columns = [str(c).strip().lower() for c in df.columns]
                    
                    for _, row in df.iterrows():
                        # Smart column detection
                        q = None
                        a = None
                        
                        # Possible column names
                        q_cols = ["question", "query", "instruction", "q"]
                        a_cols = ["answer", "response", "output", "solution", "a"]
                        
                        for col in q_cols:
                            if col in df.columns:
                                q = row[col]
                                break
                        
                        for col in a_cols:
                            if col in df.columns:
                                a = row[col]
                                break
                                
                        q = normalize_text(q)
                        a = normalize_text(a)
                        
                        if q and a and q.lower() != "nan" and a.lower() != "nan":
                            combined_data.append({"question": q, "answer": a, "source": f"upload_{fname}"})
                        else:
                            # Try iterating values if columns failed (fallback for headerless)
                            # (Skipping for now to avoid garbage)
                            pass
                
                # CSV
                elif fname.lower().endswith(".csv"):
                    df = pd.read_csv(fpath)
                    for _, row in df.iterrows():
                        q = row.get("Question") or row.get("question") or row.get("instruction")
                        a = row.get("Answer") or row.get("answer") or row.get("output")
                        q = normalize_text(q)
                        a = normalize_text(a)
                        if q and a and q != "nan" and a != "nan":
                            combined_data.append({"question": q, "answer": a, "source": f"upload_{fname}"})

                # JSON
                elif fname.lower().endswith(".json"):
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        # Expect list of dicts
                        if isinstance(data, list):
                            for item in data:
                                q = item.get("question") or item.get("instruction")
                                a = item.get("answer") or item.get("output")
                                q = normalize_text(q)
                                a = normalize_text(a)
                                if q and a:
                                    combined_data.append({"question": q, "answer": a, "source": f"upload_{fname}"})
            except Exception as e:
                print(f"Error processing {fname}: {e}")

    print(f"Total merged items: {len(combined_data)}")

    # 5. Save to data/combined.csv
    csv_rows = []
    for item in combined_data:
        content = f"Q: {item['question']}\nA: {item['answer']}"
        csv_rows.append({
            "content": content,
            "source": item["source"],
            "exact": True
        })
    
    df_combined = pd.DataFrame(csv_rows, columns=["content", "source", "exact"])
    output_csv = os.path.join("data", "combined.csv")
    df_combined.to_csv(output_csv, index=False)
    print(f"Saved {output_csv}")

    # 6. Save to data/train_qa.json
    output_json = os.path.join("data", "train_qa.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(combined_data, f, indent=2)
    print(f"Saved {output_json}")

if __name__ == "__main__":
    merge_all_data()
