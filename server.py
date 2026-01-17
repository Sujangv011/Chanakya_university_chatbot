import json
import os
import time
import datetime
from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
from rag_pipeline import answer_query, reload_data
from config import HOST, PORT
import merge_datasets
import build_faiss

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev_secret_key_do_not_use_in_prod") # Secure fallback
CORS(app)

LOG_FILE = "data/logs/query_history.json"
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASS = os.getenv("ADMIN_PASS", "admin123")  # Fallback only for dev
ADMIN_ROUTE_PATH = os.getenv("ADMIN_ROUTE_PATH", "/admin")

def load_logs():
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    except:
        return []

def save_log(entry):
    logs = load_logs()
    logs.insert(0, entry) # Prepend to show newest first
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

def get_stats_json():
    logs = load_logs()
    total = len(logs)
    missed = len([l for l in logs if l.get("low_confidence")])
    return {"total_queries": total, "missed_queries": missed, "recent_logs": logs[:50]}


# ------------------ ROUTES ------------------

@app.route("/")
def home():
    return render_template("index.html")  # Landing Page

@app.route("/chat")
def chat():
    return render_template("chat.html")  # Chat UI

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == ADMIN_USER and password == ADMIN_PASS:
            session['user'] = username
            return redirect(url_for('admin_dashboard'))
        return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route(ADMIN_ROUTE_PATH)
def admin_dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template("admin.html")

@app.route("/ask", methods=["POST"])
def ask():
    start_time = time.time()
    data = request.json
    query = data.get("query", "")
    response = answer_query(query)
    
    # Check for fallback
    is_fallback = "I specialize in Chanakya University queries" in response or "I don't know" in response
    
    elapsed = round(time.time() - start_time, 2)
    
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "query": query,
        "answer": response,
        "time_taken": elapsed,
        "low_confidence": is_fallback
    }
    save_log(log_entry)
    
    return jsonify({"answer": response})

# --- API for Dashboard ---

@app.route("/api/admin/stats")
def api_stats():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    stats = get_stats_json()
    
    # Count files in data directory
    stats['total_files'] = 0
    if os.path.exists("data"):
         stats['total_files'] = len([f for f in os.listdir("data") if os.path.isfile(os.path.join("data", f))])
    
    return jsonify(stats)

@app.route("/api/admin/files")
def api_files():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    files_list = []
    
    # 1. Base Data
    data_dir = "data"
    if os.path.exists(data_dir):
        for f in os.listdir(data_dir):
            path = os.path.join(data_dir, f)
            if os.path.isfile(path) and not f.endswith((".json", ".bin", ".pkl", ".csv")): # Filter system files
                size_kb = round(os.path.getsize(path) / 1024, 2)
                files_list.append({"name": f, "size": f"{size_kb} KB", "type": "Core"})

    # 2. Uploads
    upload_dir = os.path.join("data", "uploads")
    if os.path.exists(upload_dir):
        for f in os.listdir(upload_dir):
            path = os.path.join(upload_dir, f)
            if os.path.isfile(path):
                size_kb = round(os.path.getsize(path) / 1024, 2)
                files_list.append({"name": f, "size": f"{size_kb} KB", "type": "Upload"})

    return jsonify(files_list)

@app.route("/api/admin/files/<filename>", methods=["DELETE"])
def api_delete_file(filename):
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    
    # Secure filename to prevent directory traversal
    from werkzeug.utils import secure_filename
    filename = secure_filename(filename)
    
    # Check both locations
    path1 = os.path.join("data", filename)
    path2 = os.path.join("data", "uploads", filename)
    
    deleted = False
    if os.path.exists(path1):
        os.remove(path1)
        deleted = True
    elif os.path.exists(path2):
        os.remove(path2)
        deleted = True
        
    if deleted:
        return jsonify({"message": f"Deleted {filename}"})
    else:
        return jsonify({"error": "File not found"}), 404

@app.route("/api/admin/export_logs")
def export_logs():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    
    logs = load_logs()
    
    # Generate CSV
    def generate():
        yield "Timestamp,Query,Status,Answer,Time Taken (s)\n"
        for log in logs:
            status = "Missed" if log.get("low_confidence") else "Answered"
            # Escape quotes in CSV
            q = log.get('query', '').replace('"', '""')
            a = log.get('answer', '').replace('"', '""')
            t = log.get('timestamp', '')
            tt = log.get('time_taken', '')
            yield f'"{t}","{q}","{status}","{a}",{tt}\n'
            
    from flask import Response
    return Response(generate(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=query_logs.csv"})

@app.route("/api/admin/analytics")
def api_analytics():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    logs = load_logs()
    
    # Group by date (last 7 days)
    # This is a simple implementation. For production, use pandas or a proper DB query.
    
    # Initialize last 7 days with 0
    from datetime import datetime, timedelta
    dates = {}
    today = datetime.now().date()
    for i in range(6, -1, -1):
        date_str = (today - timedelta(days=i)).isoformat()
        dates[date_str] = 0

    for log in logs:
        try:
            # Assumes ISO format timestamp "YYYY-MM-DDTHH:MM:SS.mmmmmm"
            ts = log.get('timestamp', '')
            if ts:
                log_date = ts.split('T')[0]
                if log_date in dates:
                    dates[log_date] += 1
        except:
             continue # Skip bad formats

    return jsonify({
        "labels": list(dates.keys()),
        "data": list(dates.values())
    })

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    upload_dir = os.path.join("data", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    
    file.save(os.path.join(upload_dir, file.filename))
    return jsonify({"message": "File uploaded successfully"})

@app.route("/api/train", methods=["POST"])
def api_train():
    if 'user' not in session: return jsonify({"error": "Unauthorized"}), 401
    
    try:
        # 1. Merge all data (including uploads)
        upload_dir = os.path.join("data", "uploads")
        print(f"Merging data from {upload_dir}...")
        merge_datasets.merge_all_data(upload_dir)
        
        # 2. Rebuild FAISS index (Incremental)
        print("Updating FAISS...")
        build_faiss.update_index()
        
        # 3. Reload in-memory RAG pipeline
        print("Reloading RAG pipeline...")
        reload_data()
        
        return jsonify({"message": "Training complete. Index updated and reloaded."})
    except Exception as e:
        print(f"Train error: {e}")
        return jsonify({"error": str(e)}), 500

# ------------------ RUN ---------------------

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=True)
