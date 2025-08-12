# ================================
# ColBERT Example on Parquet Data
# ================================

import time
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import faiss
import numpy as np

# ----------------------
# 1. Load Parquet dataset
# ----------------------
# You can also use pyarrow for speed, but pandas is simpler for a demo
df = pd.read_parquet("city_articlesBigParquet.parquet")

# We’ll just take a subset for speed while testing
documents = df["text"].tolist()[:500]  # First 500 docs for example
titles = df["title"].tolist()[:500]

# ----------------------
# 2. Initialize ColBERT-like model
# ----------------------
# Here we use a BERT model; in real ColBERT you'd use the ColBERT repo or HF checkpoints
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# ----------------------
# Helper: Encode text into token embeddings
# ----------------------
def encode_colbert(text):
    """
    Encodes text into contextualized token embeddings for ColBERT-like retrieval.
    Returns a tensor of shape (num_tokens, hidden_dim).
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        outputs = model(**inputs)
        token_embeddings = outputs.last_hidden_state.squeeze(0)  # (seq_len, hidden_dim)
    return token_embeddings.cpu().numpy()

# ----------------------
# 3. Indexing phase
# ----------------------
index_start_time = time.time()

doc_embeddings = []
for doc in documents:
    emb = encode_colbert(doc)
    # In real ColBERT, embeddings are stored per token; here we'll average-pool for FAISS demo
    avg_emb = np.mean(emb, axis=0)  # shape: (hidden_dim,)
    doc_embeddings.append(avg_emb)

doc_embeddings = np.vstack(doc_embeddings).astype("float32")  # (num_docs, hidden_dim)

# Build FAISS index
dim = doc_embeddings.shape[1]  # hidden_dim
faiss_index = faiss.IndexFlatIP(dim)  # Inner product similarity
faiss_index.add(doc_embeddings)

indexing_time = time.time() - index_start_time
print(f"Indexing Time: {indexing_time:.4f} seconds")

# ----------------------
# 4. Query phase
# ----------------------
queries = [
    "capital of france",
    "largest city in Texas",
    "best programming language for AI",
    "history of the internet"
]

query_times = []
for q in queries:
    start_q = time.time()

    # Encode query (ColBERT normally uses per-token MaxSim, but here we avg-pool)
    q_emb_tokens = encode_colbert(q)
    q_emb_avg = np.mean(q_emb_tokens, axis=0).astype("float32").reshape(1, -1)

    # Search top-k
    k = 5
    scores, idxs = faiss_index.search(q_emb_avg, k)

    elapsed = time.time() - start_q
    query_times.append(elapsed)

    # Show results
    print(f"\nQuery: {q}")
    for rank, doc_idx in enumerate(idxs[0]):
        print(f"  Rank {rank+1}: {titles[doc_idx]}  (score={scores[0][rank]:.4f})")

avg_query_time = sum(query_times) / len(query_times)
print(f"\nAverage Query Time: {avg_query_time:.4f} seconds")
