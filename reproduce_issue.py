
import sys
import os

# Add local directory to path so imports work
sys.path.append(os.getcwd())

# Mock the heavy lifting parts if possible, but simplest is to just load it since we have the files.
# We need to supress stdout from the loading process to keep output clean if we want, but it's fine.

print("Importing rag_pipeline...")
try:
    from rag_pipeline import answer_query
    print("Import successful.")
except Exception as e:
    print(f"Failed to import: {e}")
    sys.exit(1)

test_queries = ["night", "randomtextthatshouldnotmatch", "hostel"]

for q in test_queries:
    print(f"\nQuery: '{q}'")
    ans = answer_query(q)
    print(f"Answer: {ans[:100]}...") # Print first 100 chars
    
    if "I specialize in Chanakya University queries" in ans or "I don't know" in ans:
         print("Result: FALLBACK (Correct for random)")
    else:
         print("Result: ANSWER (Possibly incorrect for random)")
