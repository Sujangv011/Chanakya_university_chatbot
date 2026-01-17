# Chanakya University AI Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot designed for Chanakya University. This system provides accurate, instant answers to student queries by leveraging a hybrid search approach (Keyword + Semantic) and a custom knowledge base.

## 🚀 Features

-   **Hybrid RAG Pipeline**: Combines FAISS-based semantic search with exact keyword lookups for high precision.
-   **Admin Dashboard**: secure interface to view query analytics, manage data files, and trigger model retraining.
-   **Dynamic Training**: Upload new PDF/JSON data and update the knowledge base instantly without restarting the server.
-   **Analytics & Logging**: Tracks user queries, response generation time, and fallback rates.
-   **Fallback Mechanism**: Gracefully handles out-of-domain queries by directing users to the official website.

## 🛠️ Tech Stack

-   **Backend**: Python, Flask, Flask-CORS
-   **AI/ML**: LangChain, FAISS, SentenceTransformers (`all-MiniLM-L12-v2`), HuggingFace
-   **Frontend**: HTML5, CSS3, JavaScript
-   **Data**: JSON, Pickle, FAISS Indices

## 📦 Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/YourUsername/Chanakya_university_chatbot.git
    cd Chanakya_university_chatbot
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Server**
    ```bash
    python server.py
    ```
    The app will be available at `http://localhost:5000`.

## 🖥️ Usage

-   **Student Chat**: Access the public chat interface at `/` or `/chat`.
-   **Admin Panel**: Login at `/login` to access the dashboard.
    -   *Default Credentials* (Change in `.env`): `admin` / `admin123`

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements.
