# Chanakya University AI Chatbot

A powerful RAG (Retrieval-Augmented Generation) based AI assistant designed to answer queries related to Chanakya University. This project uses fine-tuned LLMs and vector search to provide accurate information about admissions, courses, campus life, and more.

## 🚀 Features

- **Hybrid Retrieval System**: Combines exact keyword matching, training data lookups, and semantic search via FAISS for high accuracy.
- **Fine-Tuned LLM**: Utilizes a fine-tuned version of `Llama-3.2-1B` specific to Chanakya University data.
- **Admin Dashboard**: A protected interface to monitor query logs, view analytics, and manage the knowledge base.
- **Dynamic Learning**: Admins can upload new documents and retrain the knowledge base instantly via the dashboard.
- **Query Logging**: Tracks all user interactions for analysis and improvement.
- **Responsive Web Interface**: Clean and modern chat interface built with HTML/CSS.

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **Web Framework**: Flask
- **LLM Framework**: Hugging Face Transformers, PEFT, BitsAndBytes
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L12-v2`)
- **Frontend**: HTML5, CSS3, JavaScript

## 📂 Project Structure

```bash
├── data/                  # Knowledge base files (PDFs, JSONs)
│   ├── uploads/           # Uploaded files for training
│   └── logs/              # User query logs
├── falcon1b_chanakya_ft/  # Fine-tuned Falcon model checkpoints
├── llama1b_chanakya_ft/   # Fine-tuned Llama model checkpoints
├── static/                # CSS, Images, JS
├── templates/             # HTML templates (Chat, Admin, Login)
├── config.py              # Configuration settings (Model paths, Host/Port)
├── server.py              # Main Flask application entry point
├── rag_pipeline.py        # Core RAG logic (Retrieval + Generation)
├── build_faiss.py         # Script to build/update FAISS index
├── requirements.txt       # Python dependencies
└── ...
```

## ⚙️ Installation

1. **Clone the Repository**
   ```bash
   git clone <repository_url>
   cd Chanakya_university_chatbot
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Create a `.env` file in the root directory:
   ```env
   FLASK_SECRET_KEY=your_secure_secret_key
   ADMIN_USER=admin
   ADMIN_PASS=your_secure_password
   ADMIN_ROUTE_PATH=/admin
   ```

## 🚀 Usage

1. **Start the Server**
   ```bash
   python server.py
   ```

2. **Access the Chatbot**
   Open your browser and navigate to: `http://localhost:5000`

3. **Access Admin Dashboard**
   Navigate to: `http://localhost:5000/admin`
   - Login using credentials defined in your `.env` file.
   - Use the dashboard to see analytics, logs, and upload new data.

## 🔧 Training & Fine-Tuning

- **Re-indexing Data**: To update the knowledge base with new files in `data/`, run:
  ```bash
  python build_faiss.py
  ```
  *Note: This is also handled automatically via the "Train" button in the Admin Dashboard.*

- **Fine-Tuning**: Notebooks for fine-tuning functionality are located in `Lamma_experiments/` and root directory (`Fine_TuneModel_*.ipynb`).

## 🤝 Contributing

Contributions are welcome! Please fork the repository and submit a pull request for any improvements.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
