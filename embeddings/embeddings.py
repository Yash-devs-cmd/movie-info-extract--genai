from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)
text = [
    "hi my name Yash",
    "im a boy",
    "im from India"
]
vector = embeddings.embed_documents(text)

print(vector[:5])