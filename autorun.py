import subprocess

# Run BM25.py x times
for i in range(5):
    print(f"Running iteration {i + 1}...")
    subprocess.run(["python3", "SPLADE2.py"])