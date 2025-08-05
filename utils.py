import requests
import tempfile
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, UnstructuredEmailLoader
)

def download_file(url):
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception("Failed to download file")

    content_type = response.headers.get("Content-Type", "application/pdf")
    if "msword" in content_type or url.endswith(".docx"):
        suffix = ".docx"
    elif "eml" in content_type or url.endswith(".eml"):
        suffix = ".eml"
    else:
        suffix = ".pdf"

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    with open(temp_file.name, 'wb') as f:
        f.write(response.content)

    return temp_file.name

def load_file(file_path):
    if file_path.endswith(".pdf"):
        return PyPDFLoader(file_path).load()
    elif file_path.endswith(".docx"):
        return Docx2txtLoader(file_path).load()
    elif file_path.endswith(".eml"):
        return UnstructuredEmailLoader(file_path).load()
    else:
        raise Exception("Unsupported file format")
