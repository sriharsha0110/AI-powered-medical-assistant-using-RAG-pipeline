from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

print("Loading medical document...")
loader = TextLoader("data/medical.txt")
documents = loader.load()

print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,    
    chunk_overlap=30    
)
chunks = splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

print("Creating embeddings... (first time will download a small model)")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Storing in ChromaDB...")
client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection("medical_docs")
except:
    pass

collection = client.create_collection("medical_docs")

for i, chunk in enumerate(chunks):
    embedding = embeddings.embed_query(chunk.page_content)
    collection.add(
        documents=[chunk.page_content],
        embeddings=[embedding],
        ids=[f"chunk_{i}"]
    )

print(f"Done! {len(chunks)} chunks stored in ChromaDB successfully.")
print("Your medical knowledge base is ready!")