"""Implement this interface with your engine, then save a standard run.

Run from the repository root after creating a BEIR-format dataset:
    python examples/custom_retriever.py
"""

from search_evals.data import Dataset
from search_evals.retrieval import SQLiteBM25, execute, save_run


def main():
    dataset = Dataset.load("data/scifact", "train")
    # Replace with an object implementing search(query: dict, k: int) -> list[dict].
    retriever = SQLiteBM25(dataset, "runs/custom/index.sqlite", title_weight=2)
    try:
        run = execute(dataset, retriever, "custom", {"title_weight": 2})
        save_run("runs/custom/results.json", run)
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
