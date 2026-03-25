import os
import tempfile
from typing import List, Dict

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader


EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"


def get_openai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def extract_text_from_pdfs(uploaded_files) -> List[Dict]:
    """
    Extract text from uploaded PDF files.

    Returns a list of page dictionaries:
    [
        {
            "source_file": "paper1.pdf",
            "page_number": 1,
            "text": "..."
        },
        ...
    ]
    """
    pages = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name

        try:
            reader = PdfReader(temp_path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    pages.append(
                        {
                            "source_file": uploaded_file.name,
                            "page_number": i + 1,
                            "text": text,
                        }
                    )
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return pages


def chunk_text(
    pages: List[Dict],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> List[Dict]:
    """
    Split page text into overlapping character chunks.
    """
    chunks = []

    for page in pages:
        text = page["text"]
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(
                    {
                        "source_file": page["source_file"],
                        "page_number": page["page_number"],
                        "text": chunk,
                    }
                )

            if end == text_len:
                break

            start += chunk_size - overlap

    return chunks


def create_embeddings(
    client: OpenAI,
    chunks: List[Dict],
    batch_size: int = 64,
) -> np.ndarray:
    """
    Create embeddings for all chunk texts in batches.
    """
    texts = [chunk["text"] for chunk in chunks]
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Build a FAISS L2 index.
    """
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def embed_query(client: OpenAI, query: str) -> np.ndarray:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query],
    )
    vector = np.array(response.data[0].embedding, dtype="float32")
    return vector.reshape(1, -1)


def retrieve_chunks(
    client: OpenAI,
    query: str,
    index: faiss.IndexFlatL2,
    chunks: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    """
    Retrieve top-k most relevant chunks.
    """
    query_vector = embed_query(client, query)
    distances, indices = index.search(query_vector, top_k)

    retrieved = []
    for idx in indices[0]:
        if idx != -1:
            retrieved.append(chunks[idx])

    return retrieved


def build_context(retrieved_chunks: List[Dict]) -> str:
    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {i}] File: {chunk['source_file']} | Page: {chunk['page_number']}\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(context_parts)


def answer_question(
    client: OpenAI,
    question: str,
    retrieved_chunks: List[Dict],
) -> str:
    """
    Generate a grounded answer using retrieved chunks.
    """
    context = build_context(retrieved_chunks)

    system_prompt = (
        "You are a research paper assistant. "
        "Answer only from the provided context. "
        "If the answer is not in the context, say you could not find it in the uploaded papers. "
        "Be clear, accurate, and concise. "
        "When useful, mention source file names and page numbers."
    )

    user_prompt = f"""
Question:
{question}

Context:
{context}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content.strip()