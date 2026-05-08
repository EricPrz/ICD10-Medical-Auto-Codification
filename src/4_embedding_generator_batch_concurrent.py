#!/usr/bin/env python3
"""
Embedding Generator for Medical Text Classification Project
Optimized: batch requests + parallel workers
"""
import pandas as pd
import os
import sys
from pathlib import Path
import requests
import json
import numpy as np
import argparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading


# ── Constants ────────────────────────────────────────────────────────────────
DEFAULT_BATCH_SIZE = 64   # texts per Ollama call  → tunable
DEFAULT_WORKERS    = 4    # parallel HTTP threads  → tunable
# ─────────────────────────────────────────────────────────────────────────────


class OllamaEmbedder:
    """Thread-safe Ollama client with batch support."""

    def __init__(self, host="http://localhost:11434"):
        self.host = host
        # One session per thread to avoid contention
        self._local = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def get_embeddings_batch(self, texts: list[str], model_name: str) -> list[list[float] | None]:
        """
        Send a batch of texts in a single request using /api/embed.
        Returns a list of embeddings (or None for failures).
        """
        payload = {
            "model": model_name,
            "input": texts,          # ← array, no "prompt"
        }
        try:
            response = self._session().post(
                f"{self.host}/api/embed",
                json=payload,
                timeout=120,         # batch pot trigar més
            )
            response.raise_for_status()
            result = response.json()
            # /api/embed retorna {"embeddings": [[...], [...]]}
            return result.get("embeddings", [None] * len(texts))
        except Exception as e:
            print(f"\nError en batch embedding: {e}")
            return [None] * len(texts)


def generate_embeddings_for_file(
    input_file: str,
    model_name: str = "embeddinggemma:300m",
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
) -> bool:
    input_path = Path("pre_training_augmented") / input_file
    if not input_path.exists():
        print(f"Error: {input_path} no trobat")
        return False

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        print(f"Error llegint {input_path}: {e}")
        return False

    required_columns = ["Literal", "Code3"]
    if not all(col in df.columns for col in required_columns):
        print(f"Error: calen columnes {required_columns}, trobades: {list(df.columns)}")
        return False

    literals = df["Literal"].tolist()
    labels   = df["Code3"].tolist()

    # Dividim en chunks de mida batch_size
    chunks = [
        (i, literals[i : i + batch_size], labels[i : i + batch_size])
        for i in range(0, len(literals), batch_size)
    ]

    embedder = OllamaEmbedder()
    # Resultats ordenats per índex de chunk
    results: dict[int, tuple[list, list]] = {}

    def process_chunk(chunk_idx, texts, chunk_labels):
        embeddings = embedder.get_embeddings_batch(texts, model_name)
        valid_embs, valid_labels = [], []
        for emb, label, text in zip(embeddings, chunk_labels, texts):
            if emb is None:
                print(f"\nWarning: embedding fallit per: {text[:60]}...")
                continue
            valid_embs.append(emb)
            valid_labels.append(label)
        return chunk_idx, valid_embs, valid_labels

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_chunk, idx, texts, lbls): idx
            for idx, texts, lbls in chunks
        }
        with tqdm(total=len(literals), desc=f"Embeddings {input_file}", unit="text") as pbar:
            for future in as_completed(futures):
                chunk_idx, embs, lbls = future.result()
                results[chunk_idx] = (embs, lbls)
                pbar.update(len(embs))

    # Reconstruïm en ordre
    embeddings_list, labels_list = [], []
    for idx in sorted(results):
        embs, lbls = results[idx]
        embeddings_list.extend(embs)
        labels_list.extend(lbls)

    if not embeddings_list:
        print(f"Cap embedding generat per {input_file}")
        return False

    emb_dim = len(embeddings_list[0])
    col_names = [f"emb_{i}" for i in range(emb_dim)] + ["Code3"]
    output_rows = [emb + [label] for emb, label in zip(embeddings_list, labels_list)]
    output_df = pd.DataFrame(output_rows, columns=col_names)

    model_dir = Path("training_embeddings") / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / input_file
    output_df.to_csv(output_path, index=False)
    print(f"✓ Guardat a {output_path} ({len(output_df)} files, {emb_dim} dims)")
    return True


def generate_embeddings_all_files(
    model_name: str = "embeddinggemma:300m",
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
) -> None:
    input_dir = Path("pre_training_augmented")
    if not input_dir.exists():
        print(f"Error: directori {input_dir} no trobat")
        return

    csv_files = list(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"Cap CSV trobat a {input_dir}")
        return

    success = sum(
        generate_embeddings_for_file(f.name, model_name, batch_size, workers)
        for f in csv_files
    )
    print(f"\nFet: {success}/{len(csv_files)} fitxers processats correctament")


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings (optimized)")
    parser.add_argument("--model",      default="embeddinggemma:300m")
    parser.add_argument("--file",       default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="Textos per crida a Ollama (default: 64)")
    parser.add_argument("--workers",    type=int, default=DEFAULT_WORKERS,
                        help="Threads paral·lels (default: 4)")
    args = parser.parse_args()

    if args.file:
        generate_embeddings_for_file(args.file, args.model, args.batch_size, args.workers)
    else:
        generate_embeddings_all_files(args.model, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
