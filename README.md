# Intelligent Document Assistant

A Streamlit app where you upload a PDF and ask questions about it. Answers come
only from the document, and the app shows which pages they were found on.
It uses Retrieval-Augmented Generation (RAG) with Google Gemini and FAISS.

## Problem

Long documents such as annual reports are slow to read. Asking a general
chatbot about them is risky, because it may answer from memory and not from
the document. This app finds the relevant parts of the PDF first, and then asks
the language model to answer using only those parts.

## How it works

```text
PDF → extract text → split into chunks → embeddings → FAISS index
                                                         │
Question → embedding → top 3 similar chunks ─────────────┘
                              │
              prompt (chunks + question) → Gemini → answer + source pages
```

1. **Text extraction:** `PyPDFLoader` reads the PDF page by page.
2. **Chunking:** the text is split into chunks of 1,000 characters with an
   overlap of 200, so a sentence cut at a chunk edge is not lost.
3. **Embeddings:** each chunk is turned into a vector with the Hugging Face
   model `all-MiniLM-L6-v2`, which runs on your computer.
4. **Vector search:** the vectors go into a FAISS index. The question is
   embedded in the same way, and the 3 most similar chunks are retrieved.
5. **Answer:** the chunks and the question are sent to `gemini-2.5-flash`
   with the instruction to answer only from the given context, or to say that
   the answer was not found.
6. **Sources:** the page numbers of the retrieved chunks are shown with the
   answer.

## Screenshots

<!-- Add your own screenshots to the screenshots/ folder and keep these lines -->
![Example question and answer 1](screenshots/answer1.png)
![Example question and answer 2](screenshots/answer2.png)

## Sample document

`Data/nvda-20260125.pdf` is a public NVIDIA annual report that I used for
testing. Example questions:

- What products does NVIDIA sell?
- How does NVIDIA generate revenue?
- What are the company's risk factors?
- What is NVIDIA's AI strategy?

## Experiments notebook

`Intelligent_doc.ipynb` explores each step on the sample report: loading and
cleaning the text, chunking, embeddings, FAISS search and a first Gemini
answer. The notebook tests chunks of 500 characters and 2 retrieved chunks,
while the app uses the values above (1,000 / 200 / 3).

## Limitations

- Retrieval is not perfect. In notebook tests, a broad question about
  products first returned an investor-relations chunk, so very general
  questions can retrieve less useful text. Specific questions work better.
- I have not measured answer accuracy with a test set.
- Scanned PDFs (images without text) are not supported, because there is no
  OCR step.
- One PDF at a time, and each question is answered on its own, with no
  conversation memory.
- The index is kept in memory and is lost when the page is refreshed.
- It needs an internet connection and a Gemini API key. The embedding model
  is downloaded the first time the app runs.

## Future improvements

- Conversation memory for follow-up questions
- OCR for scanned PDFs and support for several PDFs
- Measure retrieval quality with a set of test questions
- Re-rank the retrieved chunks before answering
- Move to the `langchain-huggingface` package, because the embedding class
  used here is marked as deprecated

## Project structure

```text
intelligent-document-assistant/
├── app.py                  Streamlit app
├── Intelligent_doc.ipynb   Step-by-step experiments
├── Data/
│   └── nvda-20260125.pdf   Sample document
├── screenshots/
├── requirements.txt
├── .env.example            Template for the API key
└── README.md
```

## How to run

1. Clone the repository and open the folder.
2. Install the libraries:

```bash
pip install -r requirements.txt
```

3. Create a free API key in Google AI Studio. Copy `.env.example` to `.env`
   and put your key in it:

```text
GEMINI_API_KEY=your_api_key_here
```

4. Start the app:

```bash
streamlit run app.py
```

5. Upload a PDF in the sidebar, click **Process Document**, and ask a question.

The `.env` file is listed in `.gitignore`, so your key is not uploaded.

## Tools

Python, Streamlit, LangChain (PDF loader, text splitter, FAISS wrapper), FAISS,
Hugging Face sentence-transformers, Google Gemini API, python-dotenv, pypdf

## Author

Sagar Bhawal — [GitHub](https://github.com/Sagar-Bhawal) |
[LinkedIn](https://www.linkedin.com/in/sagar-bhawal-957638245/)
