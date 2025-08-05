from dotenv import load_dotenv
import os
from pinecone import Pinecone

load_dotenv()  # Load variables from .env file

api_key = os.getenv("PINECONE_API_KEY")
print("API KEY:", api_key)  # Debug print

pc = Pinecone(api_key=api_key)

INDEX_NAME = "hackrx-docs"

if INDEX_NAME in pc.list_indexes().names():
    pc.delete_index(INDEX_NAME)
    print(f"✅ Deleted index '{INDEX_NAME}'")
else:
    print("ℹ️ Index not found")
