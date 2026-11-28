from pathlib import Path

from dotenv import load_dotenv
from google import genai
import numpy as np
from sentence_transformers import SentenceTransformer

#database
data_path = Path(__file__).with_name("data.txt")
docs = [line.strip() for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
#embedding
embedder = SentenceTransformer("all-MiniLM-L6-v2")
doc_vector = embedder.encode(docs)
print("matrix shape: ", doc_vector.shape)

#retrival
#query
query = "Compare LoRA and Loreal Shampoo"
q_vector = embedder.encode([query])[0]
#cosine similarity
dot_products = np.dot(doc_vector, q_vector)
norm = np.linalg.norm(doc_vector, axis=1) * np.linalg.norm(q_vector)
scores = dot_products / norm
#picking
k=3
best_indexes = np.argsort(scores)[-k:][::-1]
best_docs = [docs[i] for i in best_indexes]
context = "\n".join(best_docs)

print("Best matches: ")
for i in best_indexes:
    print(f" [{scores[i]:.3f}] {docs[i]}")

#Generator
load_dotenv()
client = genai.Client()
prompt = f"""Answer using ONLY the context below. If part of the answer is missing from the context, state clearly what is missing.
    Context: {context}
    Question: {query}"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)
print("\nFinal RAG Answer: ", response.text)