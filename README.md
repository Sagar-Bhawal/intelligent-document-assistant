# 📄 Intelligent Document Assistant (IDA)

An AI-powered document question-answering system that allows users to upload PDF documents and ask questions in natural language. The application uses **Retrieval-Augmented Generation (RAG)** with **Google Gemini 2.5 Flash**, **FAISS**, and **LangChain** to provide accurate answers based on the uploaded document.

---

## 🚀 Features

- 📂 Upload any PDF document
- 🔍 Intelligent semantic search using FAISS
- 🤖 AI-powered answers with Google Gemini 2.5 Flash
- 📄 Displays source page numbers
- ⚡ Fast document retrieval using vector embeddings
- 💻 Interactive Streamlit web interface
- 🧠 Retrieval-Augmented Generation (RAG) pipeline

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Google Gemini API
- LangChain
- FAISS
- PyPDF
- python-dotenv

---

## 📂 Project Structure

```
Intelligent Document Assistant/
│
├── app.py                 # Streamlit application
├── .env                   # Gemini API Key
├── requirements.txt       # Required libraries
├── README.md
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/intelligent-document-assistant.git

cd intelligent-document-assistant
```

### Create Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Gemini API Key

Create a `.env` file in the project folder.

```env
GEMINI_API_KEY=YOUR_API_KEY
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will automatically open in your browser.

---

## 🖥️ How It Works

1. Upload a PDF document.
2. The PDF is processed and divided into text chunks.
3. Text chunks are converted into vector embeddings.
4. FAISS creates a vector database.
5. User asks a question.
6. Relevant chunks are retrieved.
7. Google Gemini generates the final answer using the retrieved context.
8. Source page numbers are displayed.

---

## 🔄 RAG Workflow

```
User Uploads PDF
        │
        ▼
PDF Loading
        │
        ▼
Text Chunking
        │
        ▼
Embedding Generation
        │
        ▼
FAISS Vector Database
        │
        ▼
Semantic Retrieval
        │
        ▼
Prompt Construction
        │
        ▼
Google Gemini 2.5 Flash
        │
        ▼
Final Answer + Source Pages
```

---

## 📷 Application Preview

Add screenshots here after running the application.

```
Home Screen

PDF Upload

Generated Answer

Source Pages
```

---

## 🎯 Learning Outcomes

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- Vector Databases (FAISS)
- Large Language Models (LLMs)
- LangChain Integration
- Prompt Engineering
- Streamlit Deployment

---

## 📌 Future Enhancements

- Support multiple PDF documents
- Chat history
- Conversation memory
- Highlight answer inside the PDF
- Download answers as PDF or TXT
- OCR support for scanned PDFs
- Multi-language support
- Cloud deployment

---

## 👨‍💻 Author

**Sagar B**

Aspiring Data Analyst | Data Scientist | Machine Learning Enthusiast

GitHub: https://github.com/yourusername

LinkedIn: https://linkedin.com/in/yourprofile

---

## 📄 License

This project is developed for educational and learning purposes.