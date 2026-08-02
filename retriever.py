import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def setup_retriever():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # EXACT PATH FIX: Looks directly inside the current directory for knowledge_base
    kb_path = os.path.join(current_dir, "knowledge_base")
    
    print(f"Loading markdown files from: {kb_path}")
    
    documents = []
    
    if not os.path.exists(kb_path):
        raise FileNotFoundError(f"CRITICAL ERROR: The path does not exist. Check this path: {kb_path}")

    for filename in os.listdir(kb_path):
        if filename.endswith(".md"):
            file_path = os.path.join(kb_path, filename)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                    content = file.read()
                    doc = Document(
                        page_content=content,
                        metadata={"source": filename}
                    )
                    documents.append(doc)
            except Exception as e:
                print(f"Failed to load {filename}: {e}")

    print(f"Successfully loaded {len(documents)} documents.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(documents)

    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_function)
    
    # Fetch the top 6 most relevant chunks instead of just 4
    return vectorstore.as_retriever(search_kwargs={"k": 6})