import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()


def initialize_knowledge_base_from_pdf():
    pdf_filename = "nasa_cmapss_maintenance_core.pdf"
    if not os.path.exists(pdf_filename):
        raise FileNotFoundError(
            f"🚨 Could not find {pdf_filename} in the current directory. Please check the path!")

    print(f"loading {pdf_filename}........")
    loader = PyPDFLoader(pdf_filename)
    raw_documents = loader.load()
    print(f"Successfully loaded {len(raw_documents)} pages from the PDF.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )
    chunked_docs = text_splitter.split_documents(raw_documents)
    print(
        f"Splitted pages into {len(chunked_docs)} individual text chunks for processing.")

    print("Loading Hugging Face Embedding Model............")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2")

    print("Indexing text chunks to Chroma VetorDB............")
    vector_store = Chroma.from_documents(
        documents=chunked_docs,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print("🚀 Database successfully initialized locally using real NASA PDF document!")
    return vector_store


if __name__ == "__main__":
    initialize_knowledge_base_from_pdf()
