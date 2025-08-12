import csv
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM

# 1. LOAD DATA FROM PARQUET (no timing indexing)
def load_corpus_parquet(parquet_path, text_column="text", title_column="title"):
    df = pd.read_parquet(parquet_path, columns=[title_column, text_column])
    corpus = df[text_column].astype(str).tolist()
    titles = df[title_column].astype(str).tolist()
    return titles, corpus

# 2. SPLADE Encoding Function
def splade_encode(text, model, tokenizer):
    with torch.no_grad():
        encoded = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        relu = F.relu(logits)
        sparse_activations = torch.log1p(relu)
        sparse_vec = torch.max(sparse_activations, dim=1).values
        return sparse_vec.squeeze(0).cpu().numpy()

# 3. SPLADE Benchmarking Function (with CSV writing)
def benchmark_splade(titles, corpus, queries, model_name="naver/splade-cocondenser-ensembledistil", warmup=True):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()

    # Index all documents once
    start_index = time.time()
    doc_vectors = [splade_encode(doc, model, tokenizer) for doc in corpus]
    doc_vectors = np.vstack(doc_vectors)
    indexing_time = time.time() - start_index

    # Warmup queries if needed
    if warmup:
        for q in queries:
            _ = splade_encode(q, model, tokenizer)

    query_times = []

    # Prepare CSV file for writing top 100 results of all queries
    output_file = "splade_top100_results.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "rank", "title", "score"])  # header

        for q in queries:
            start_query = time.time()
            query_vec = splade_encode(q, model, tokenizer)
            scores = np.dot(doc_vectors, query_vec)
            query_time = time.time() - start_query
            query_times.append(query_time)

            # Get top 100 results for this query
            top_n = 100
            top_idxs = np.argsort(scores)[::-1][:top_n]

            # Write each top result to CSV
            for rank, idx in enumerate(top_idxs, start=1):
                writer.writerow([q, rank, titles[idx], scores[idx]])

    avg_query_time = np.mean(query_times)

    # Optionally print top 3 results for first query (for quick demo)
    top_n_demo = 3
    first_query_vec = splade_encode(queries[0], model, tokenizer)
    first_scores = np.dot(doc_vectors, first_query_vec)
    top_idxs_demo = np.argsort(first_scores)[::-1][:top_n_demo]
    print(f"\nTop {top_n_demo} results for query '{queries[0]}':")
    for idx in top_idxs_demo:
        print(f"{titles[idx]} — score: {first_scores[idx]:.4f}")

    return indexing_time, avg_query_time


# 4. MAIN SCRIPT EXAMPLE USAGE
if __name__ == "__main__":
    titles, corpus = load_corpus_parquet("city_articlesBigParquet.parquet")
    print(f"Loaded {len(corpus)} documents.")

    queries = [
        "capital of france",
        "largest city in Texas",
        "best programming language for AI",
        "history of the internet"
    ]

    splade_indexing, splade_query = benchmark_splade(titles, corpus, queries)

    print("\n=== SPLADE Benchmark Results ===")
    print(f"Indexing time: {splade_indexing:.4f} seconds")
    print(f"Average query time: {splade_query:.6f} seconds")
