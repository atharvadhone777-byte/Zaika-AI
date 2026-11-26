
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

result = client.models.embed_content(
    model="gemini-embedding-2",
    contents="How can I make pasta without milk?"
)

embedding = result.embeddings[0].values

print("Embedding successful!")
print("Dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
