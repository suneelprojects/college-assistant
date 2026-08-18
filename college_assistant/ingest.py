from hashlib import sha256
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION = "college_policy_v2"

def chunk_id(document):
    identity = (
        f"{document.metadata.get('source', '')}|"
        f"{document.metadata.get('page', '')}|"
        f"{document.page_content}"
    )
    return sha256(identity.encode("utf-8")).hexdigest()


def load_pdfs():
    documents = []

    for pdf_path in sorted (DATA_DIR.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf_path)).load()

        for page in pages:
            page.metadata["source"] = pdf_path.name
            page.metadata["document_type"] = "college_policy"

        documents.extend(pages)

    return documents

def build_index():
    pages = load_pdfs()

    if not pages:
        raise ValueError("No PDF files found inside data/")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(pages)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-V2",
        encode_kwargs={"normalize_embeddings": True},
    )

    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )

    store.add_documents(
        documents=chunks,
        ids=[chunk_id(chunk) for chunk in chunks],
    )

    print(f"Indexed {len(chunks)} chunks from {len(pages)} pages")

if __name__ == "__main__":
    build_index()