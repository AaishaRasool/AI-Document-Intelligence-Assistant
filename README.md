# AI-Powered Document Intelligence Assistant

An AI-powered PDF question-answering application that extracts information from uploaded documents and generates context-grounded answers using Google Gemini.

## Features

- Upload multiple PDF documents.
- Extract text and split it into overlapping chunks.
- Retrieve relevant content using TF-IDF and cosine similarity.
- Generate answers using Google Gemini.
- Display document names and page references.
- Clear the indexed document collection.

## Technology Stack

- Python
- Streamlit
- PyMuPDF
- Scikit-learn
- Google GenAI SDK

## How It Works

1. Upload PDF documents.
2. Extract and split document text into overlapping chunks.
3. Retrieve relevant chunks using TF-IDF and cosine similarity.
4. Send retrieved context to Gemini.
5. Generate answers grounded in the uploaded documents.
6. Display source references.

## Installation

Clone the repository:

    git clone https://github.com/AaishaRasool/ai-document-intelligence-assistant.git
    cd ai-document-intelligence-assistant

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## API Configuration

Get an API key from https://aistudio.google.com/

Set it in PowerShell:

    AQ.Ab8RN6LK8-lg5Sl5HZcJlhUOr4KnEikqtcs0t9JpCMpeAojg6A="your_api_key_here"

Alternatively, enter the key in the application sidebar.

Never commit API keys or .env files.

## Run

    streamlit run app.py

## Technical Note

This project implements a lightweight Retrieval-Augmented Generation (RAG) workflow. Retrieval uses TF-IDF and cosine similarity, not neural embeddings or an external vector database.

## License

Created for educational and portfolio purposes.
