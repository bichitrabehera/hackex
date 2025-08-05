import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils import download_file, load_file
from functools import lru_cache
import hashlib

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
INDEX_NAME = "hackrx-docs"
EMBEDDING_DIMENSION = 768

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

# Initialize Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)

# Create index if not exists
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

def hash_url(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()

@lru_cache(maxsize=10)
def create_retriever_from_url(url: str):
    print(f"🔍 Loading retriever for: {url}")
    file_path = download_file(url)
    raw_docs = load_file(file_path)

    # Generate a hash for this document (for namespace)
    doc_hash = hash_url(url)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.split_documents(raw_docs)

    # Check if this document hash already exists in Pinecone
    index = pc.Index(INDEX_NAME)
    stats = index.describe_index_stats()
    existing_namespaces = stats.get("namespaces", {}).keys()

    if doc_hash not in existing_namespaces:
        print(f"📤 Uploading {len(docs)} chunks to Pinecone under namespace: {doc_hash}")
        PineconeVectorStore.from_documents(
            documents=docs,
            embedding=embeddings,
            index_name=INDEX_NAME,
            namespace=doc_hash  # <== Namespace to avoid duplicates
        )
    else:
        print(f"✅ Reusing existing namespace: {doc_hash}")

    # Create retriever
    vector_store = PineconeVectorStore.from_existing_index(
        index_name=INDEX_NAME,
        embedding=embeddings,
        namespace=doc_hash
    )

    return vector_store.as_retriever(search_kwargs={"k": 3})
