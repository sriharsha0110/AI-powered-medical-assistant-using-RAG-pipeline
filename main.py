from fastapi import FastAPI
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import chromadb
import os

load_dotenv()

app = FastAPI()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("medical_docs")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask(payload: Question):
    user_question = payload.question

    question_vector = embeddings.embed_query(user_question)

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=3
    )

    retrieved_chunks = results["documents"][0]

    context = "\n".join(retrieved_chunks)
    prompt = f"""You are LifeLine AI, a precise medical assistant.
Use ONLY the context below to answer. 
Give a single, clear, accurate sentence. No extra information.

Context:
{context}

Question: {user_question}

Answer:"""

    response = llm.invoke(prompt)

    return {
        "question": user_question,
        "answer": response.content,
        "source_chunks": retrieved_chunks
    }

@app.get("/")
def root():
    return {"message": "LifeLine AI is running!"}