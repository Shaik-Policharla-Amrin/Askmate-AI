
import hashlib
import chromadb
import streamlit as st

from pypdf import PdfReader
from io import BytesIO

EMBEDDING_MODEL = "gemini-embedding-001"


@st.cache_resource
def get_vector_db():
    """Create a ChromaDB client shared across Streamlit reruns."""
    return chromadb.PersistentClient(path="./chroma_db")


def get_user_collection(username):
    """Give every user an isolated document collection."""

    user_id = hashlib.sha256(
        username.encode()
    ).hexdigest()[:20]

    return get_vector_db().get_or_create_collection(
        name=f"user_{user_id}",
        metadata={"hnsw:space": "cosine"}
    )


def extract_pdf(uploaded_file):
    """Extract text from each PDF page."""

    reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    pages = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number
            })

    return pages


def split_into_chunks(
    pages,
    chunk_size=1000,
    overlap=150
):
    """Split extracted text into overlapping chunks."""

    chunks = []

    for page in pages:
        text = page["text"]

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk = text[start:end].strip()

            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks


def generate_embeddings(client, texts):
    """Generate embeddings in batches."""

    all_embeddings = []

    for start in range(0, len(texts), 50):

        batch = texts[start:start + 50]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch
        )

        all_embeddings.extend([
            item.values
            for item in response.embeddings
        ])

    return all_embeddings


def index_pdf(client, collection, uploaded_file):
    """Complete PDF indexing pipeline."""

    pages = extract_pdf(uploaded_file)

    if not pages:
        raise ValueError(
            "No extractable text found in this PDF."
        )

    chunks = split_into_chunks(pages)

    if not chunks:
        raise ValueError("No text chunks generated.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(
        client, texts
    )

    # Replace an earlier upload with the same filename
    existing = collection.get(
        where={"source": uploaded_file.name}
    )

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=[
            hashlib.sha256(
                f"{uploaded_file.name}:{i}:{chunk['page']}".encode()
            ).hexdigest()
            for i, chunk in enumerate(chunks)
        ],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": uploaded_file.name,
                "page": chunk["page"]
            }
            for chunk in chunks
        ]
    )

    return len(chunks)


def retrieve_context(
    client,
    collection,
    question,
    top_k=4
):
    """Find the most relevant document chunks."""

    if collection.count() == 0:
        return []

    query_embedding = generate_embeddings(
        client, [question]
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "text": document,
            "source": metadata["source"],
            "page": metadata["page"],
            "distance": distance
        })

    return retrieved
