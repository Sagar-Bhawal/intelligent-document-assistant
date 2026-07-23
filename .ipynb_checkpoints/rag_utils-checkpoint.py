# ==========================================================
# Intelligent Document Assistant (IDA)
# RAG Utility Functions
# ==========================================================

import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# ==========================================================
# Process Uploaded PDF
# ==========================================================

def process_pdf(uploaded_file, api_key):
    """
    Process an uploaded PDF and create a FAISS vector database.

    Parameters:
        uploaded_file : Uploaded PDF from Streamlit
        api_key (str) : Gemini API Key

    Returns:
        FAISS : Vector database
    """

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        pdf_path = temp_file.name

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split document into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # Create Gemini Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )

    # Create FAISS Vector Store
    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_db


# ==========================================================
# Prompt Template
# ==========================================================

def create_prompt(context, question):
    """
    Create the prompt for Gemini.
    """

    prompt = f"""
You are an Intelligent Document Assistant.

Use ONLY the provided context to answer the user's question.

If the answer is not available in the context, reply:

"I could not find the answer in the uploaded document."

----------------------------

Context:

{context}

----------------------------

Question:

{question}

----------------------------

Answer:
"""

    return prompt


# ==========================================================
# Question Answering
# ==========================================================

def ask_question(question, vector_db, client, k=3):
    """
    Retrieve relevant document chunks and generate an answer.

    Parameters:
        question (str) : User question
        vector_db      : FAISS Vector Store
        client         : Gemini Client
        k (int)        : Number of chunks to retrieve

    Returns:
        dict
    """

    # Retrieve relevant chunks
    retrieved_docs = vector_db.similarity_search(
        query=question,
        k=k
    )

    # Build Context
    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    # Create Prompt
    prompt = create_prompt(
        context=context,
        question=question
    )

    # Generate Gemini Response
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    # Extract Source Pages
    pages = []

    for doc in retrieved_docs:

        page = doc.metadata.get("page", 0) + 1

        if page not in pages:
            pages.append(page)

    # Return Result
    return {
        "answer": response.text,
        "pages": pages
    }