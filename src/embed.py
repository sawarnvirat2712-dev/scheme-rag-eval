import pandas as pd
import numpy as np
import faiss
import re
import os
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
ch = pd.read_json("data/parsed/chunks.jsonl", lines=True)


def for_embedding(t):
    return re.sub(r"[#*]+", "", t)       # strip markdown noise


texts = [for_embedding(t) for t in ch["text"]]

model = SentenceTransformer(MODEL)
emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                   normalize_embeddings=True)

os.makedirs("index", exist_ok=True)
np.save("index/embeddings.npy", emb)

# inner product = cosine on normalized vectors
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb.astype("float32"))
faiss.write_index(index, "index/faiss.index")
print("indexed", index.ntotal, "chunks, dim", emb.shape[1])
