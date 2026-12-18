import hashlib
from io import BytesIO

import chromadb
import streamlit as st
from google.genai import types
from pypdf import PdfReader

EMBEDDING_MODEL = "gemini-embedding-001"
MAX_DISTANCE = 0.5  # lower = stricter. Chunks farther than this are ignored.


@st.cache_resource
def get_vector_db():
    """One ChromaDB client shared across Streamlit reruns."""
    return chromadb.PersistentClient(path="./chroma_db")


def get_user_collection(username):
    """Every user gets a private document collection."""
    user_id = hashlib.sha256(username.encode()).hexdigest()[:20]
    return get_vector_db().get_or_create_collection(
        name=f"user_{user_id}",
        metadata={"hnsw:space": "cosine"},
    )


def extract_pdf(uploaded_file):
    """Return the text of each PDF page."""
    reader = PdfReader(BytesIO(uploaded_file.getvalue()))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "page": number})
    return pages


def split_into_chunks(pages, chunk_size=1000, overlap=150):
    """Split page text into overlapping chunks."""
    chunks = []
    for page in pages:
        text = page["text"]
        for start in range(0, len(text), chunk_size - overlap):
            chunk = text[start:start + chunk_size].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page["page"]})
    return chunks


def generate_embeddings(client, texts, task_type):
    """Embed texts in batches of 50."""
    vectors = []
    for start in range(0, len(texts), 50):
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts[start:start + 50],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(item.values for item in response.embeddings)
    return vectors


def index_pdf(client, collection, uploaded_file):
    """Read, chunk, embed and store one PDF. Returns the chunk count."""
    pages = extract_pdf(uploaded_file)
    if not pages:
        raise ValueError(
            f"No readable text in {uploaded_file.name}. Scanned PDFs are not supported."
        )

    chunks = split_into_chunks(pages)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(client, texts, "RETRIEVAL_DOCUMENT")

    # Replace an earlier upload with the same filename
    delete_document(collection, uploaded_file.name)

    collection.add(
        ids=[
            hashlib.sha256(f"{uploaded_file.name}:{i}".encode()).hexdigest()
            for i in range(len(chunks))
        ],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"source": uploaded_file.name, "page": chunk["page"]} for chunk in chunks
        ],
    )
    return len(chunks)


def list_documents(collection):
    """Names of the PDFs this user has indexed."""
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    return sorted({m["source"] for m in metadatas})


def delete_document(collection, filename):
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def retrieve_context(client, collection, question, top_k=4, max_distance=MAX_DISTANCE):
    """Find the most relevant chunks. max_distance=None keeps all top_k chunks."""
    total = collection.count()
    if total == 0:
        return []

    query_embedding = generate_embeddings(client, [question], "RETRIEVAL_QUERY")[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
    )

    retrieved = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        if max_distance is None or distance <= max_distance:
            retrieved.append(
                {"text": text, "source": meta["source"], "page": meta["page"]}
            )
    return retrieved