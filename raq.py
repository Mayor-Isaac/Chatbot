from pypdf import PdfReader
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

model = HuggingFaceEmbeddings(
   model_name="sentence-transformers/all-MiniLM-L6-v2",
   encode_kwargs={"normalize_embeddings": True} # Normalize the embeddings
)

vector_store = Chroma(
    collection_name="medical_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"}
)

def generate_id(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
    ]

def read_pdf_file(file_name):
    docs = []
    
    reader = PdfReader(file_name)
    
    for i, page in enumerate(reader.pages):
        doc = Document(page_content = page.extract_text() or "", metadata={"source" : file_name, "page": i+1} )
        docs.append(doc)
    return docs

def main():
    docs = read_pdf_file('symptoms.pdf') 
    
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, #approximately 110 tokens per chunk
        chunk_overlap=10 #overlap between chunks
    )
    
    chunks = splitter.split_documents(docs)
    
    # print(f'Length of chunks: {len(chunks)}')
    # print(f'First chunk: {chunks[0].page_content}')
    
    # texts = [chunk.page_content for chunk in chunks]
    
    # vectors = model.embed_documents(texts)
    
    # print(f'Length of vectors: {len(vectors)}')
    # print(f'First vector: {vectors[0]}')
    
    ids = generate_id(chunks)
    
    # print(f'First: {ids[0]}')
    
    vector_store.add_documents(chunks, ids=ids)
    
    all_doc = vector_store.get()
    
    print(f'Length of all documents: {len(all_doc['documents'])}')
    print(f'First ID: {all_doc['ids'][0]}')
    print(f'First document: {all_doc['documents'][0]}')
    print(f'First Metadata: {all_doc['metadatas'][0]}')

if __name__ == "__main__":
    main()