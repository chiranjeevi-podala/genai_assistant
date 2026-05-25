from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# FREE embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def create_vector_store(docs):
    texts = [doc.page_content for doc in docs]

    embeddings = model.encode(texts)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    return index, texts


def search(query, index, texts, k=2):
    q_emb = model.encode([query])
    _, idx = index.search(np.array(q_emb), k)

    return [texts[i] for i in idx[0]]