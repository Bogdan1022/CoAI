from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os
load_dotenv(Path(".env"))
print("Key prefix:", os.getenv("OPENAI_API_KEY")[:10])
client = OpenAI()
resp = client.embeddings.create(model="text-embedding-3-small", input="hello world")
print("OK, dims:", len(resp.data[0].embedding))
