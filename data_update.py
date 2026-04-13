import os
import argparse
import hashlib
import shutil
import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader

# ------------------------
# Setup
# ------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

HASH_DB_PATH = PROCESSED_DIR / ".hash_db.json"
MANIFEST_PATH = PROCESSED_DIR / ".manifest.json"
INDEX_MANIFEST_PATH = PROCESSED_DIR / ".index_manifest.json"
CHUNK_CACHE_PATH = PROCESSED_DIR / ".chunk_cache.json"

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "rag_collection"

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# ------------------------
# Embedding Model (singleton)
# ------------------------
_model = None

def get_model():
    global _model
    if _model is None:
        logging.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


# ------------------------
# JSON helpers
# ------------------------
def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

def save_json(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------
# Hash
# ------------------------
def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def get_chunk_hash(chunk: str) -> str:
    return hashlib.md5(chunk.encode("utf-8")).hexdigest()


def get_file_signature(path: Path, text: str) -> dict:
    return {
        "hash": compute_hash(text),
        "mtime": path.stat().st_mtime
    }


# ------------------------
# Cleaning
# ------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ------------------------
# Loaders
# ------------------------
def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def load_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def load_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        return "\n\n".join([(p.extract_text() or "") for p in reader.pages])
    except Exception as e:
        logging.warning(f"PDF failed: {path.name}, {e}")
        return ""


# ------------------------
# Document Classification
# ------------------------
def classify_document(file_name: str) -> str:
    name = file_name.lower()
    if any(k in name for k in ["survey", "review", "systematic", "mapping", "overview"]):
        return "survey"
    elif any(k in name for k in [
        "ecg", "signal", "arrhythmia", "physionet", "mit-bih",
        "cardiac", "wearable", "neurovascular", "diabetes",
        "patient", "clinical", "monitoring", "lightweight", "anomaly"
    ]):
        return "medical"
    elif any(k in name for k in [
        "onnx", "jetson", "stm", "tflite", "litert", "pytorch",
        "nordic", "nrf", "x-cube", "quantization", "optimization",
        "benchmark", "mlperf", "deploy", "inference", "distill",
        "compression", "pruning", "prune"
    ]):
        return "engineering"
    return "general"

def get_chunk_params(doc_type: str) -> Tuple[int, int]:
    return {
        "survey": (500, 100),
        "medical": (400, 80),
        "engineering": (300, 60),
        "general": (400, 80),
    }.get(doc_type, (400, 80))


# ------------------------
# Chunking
# ------------------------
def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]


def chunk_text(paragraphs: List[str], max_tokens: int) -> List[str]:
    chunks = []
    current = ""

    for para in paragraphs:
        candidate = current + "\n" + para if current else para

        if len(candidate) > max_tokens * 3:
            if current:
                chunks.append(current)
            current = para
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def chunk_with_overlap(chunks: List[str], overlap_ratio: float = 0.15) -> List[str]:
    if not chunks:
        return []

    final = []
    prev_tail = ""

    for c in chunks:
        merged = prev_tail + "\n" + c if prev_tail else c
        final.append(merged)

        words = c.split()
        tail_size = max(1, int(len(words) * overlap_ratio))
        prev_tail = " ".join(words[-tail_size:])

    return final


# ------------------------
# File Processing (INCREMENTAL CORE)
# ------------------------
def process_files(rebuild: bool = False) -> Dict[str, Path]:
    if rebuild:
        shutil.rmtree(PROCESSED_DIR, ignore_errors=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    hash_db = {} if rebuild else load_json(HASH_DB_PATH)
    manifest = {} if rebuild else load_json(MANIFEST_PATH)

    processed = {}

    for file in RAW_DIR.glob("*"):
        if file.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue

        if file.suffix == ".txt":
            raw = load_txt(file)
        elif file.suffix == ".md":
            raw = load_md(file)
        else:
            raw = load_pdf(file)

        cleaned = clean_text(raw)
        if not cleaned:
            continue

        signature = get_file_signature(file, cleaned)

        old = manifest.get(file.name)

        if (
            not rebuild
            and old
            and old["hash"] == signature["hash"]
            and old.get("mtime") == signature["mtime"]
        ):
            processed[file.name] = PROCESSED_DIR / f"{file.stem}.txt"
            continue

        out_path = PROCESSED_DIR / f"{file.stem}.txt"
        out_path.write_text(cleaned, encoding="utf-8")

        hash_db[file.name] = signature["hash"]
        manifest[file.name] = signature

        processed[file.name] = out_path

        logging.info(f"Processed: {file.name}")

    save_json(HASH_DB_PATH, hash_db)
    save_json(MANIFEST_PATH, manifest)

    return processed


# ------------------------
# Index Building (FULLY ENHANCED INCREMENTAL)
# ------------------------
def build_index(processed_files: Dict[str, Path], rebuild: bool = False):
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    model = get_model()

    index_manifest = {} if rebuild else load_json(INDEX_MANIFEST_PATH)
    chunk_cache = {} if rebuild else load_json(CHUNK_CACHE_PATH)

    total_chunks = 0

    for file_name, path in processed_files.items():
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue

        file_hash = compute_hash(text)

        if not rebuild and index_manifest.get(file_name) == file_hash:
            logging.info(f"Skip indexing (unchanged): {file_name}")
            continue

        doc_type = classify_document(file_name)
        max_tokens, _ = get_chunk_params(doc_type)

        raw_chunks = chunk_text(split_paragraphs(text), max_tokens)
        chunks = chunk_with_overlap(raw_chunks)

        base_hash = hashlib.md5(file_name.encode()).hexdigest()[:10]
        now = datetime.utcnow().isoformat()

        new_texts = []
        new_ids = []
        new_meta = []
        new_chunk_hashes = []

        for i, chunk in enumerate(chunks):
            chash = get_chunk_hash(chunk)

            # chunk-level incremental skip
            #if not rebuild and chunk_cache.get(chash) == "indexed":
            #    continue

            new_texts.append(chunk)
            new_ids.append(f"{base_hash}_{i}")
            new_chunk_hashes.append(chash)

            new_meta.append({
                "source": file_name,
                "chunk_id": i,
                "doc_type": doc_type,
                "chunk_hash": chash,
                "timestamp": now
            })

        if not new_texts:
            logging.info(f"Skip (all chunks unchanged): {file_name}")
            continue

        embeddings = model.encode(
            new_texts,
            batch_size=32,
            normalize_embeddings=True
        ).tolist()

       # 刪除此文件的舊 chunk，避免新舊並存
        if not rebuild:
            try:
                existing = collection.get(where={"source": file_name})
                if existing and existing["ids"]:
                    collection.delete(ids=existing["ids"])
            except Exception:
                pass
             
        collection.add(
            ids=new_ids,
            documents=new_texts,
            embeddings=embeddings,
            metadatas=new_meta
        )

        for ch in new_chunk_hashes:
            chunk_cache[ch] = "indexed"

        index_manifest[file_name] = file_hash

        total_chunks += len(new_texts)
        logging.info(f"Indexed: {file_name} ({len(new_texts)} chunks)")

    save_json(INDEX_MANIFEST_PATH, index_manifest)
    save_json(CHUNK_CACHE_PATH, chunk_cache)

    logging.info(f"TOTAL chunks: {total_chunks}")
    logging.info(f"DB count: {collection.count()}")


# ------------------------
# Main
# ------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    processed = process_files(args.rebuild)

    if not processed:
        logging.warning("No files processed")
        return

    build_index(processed, args.rebuild)


if __name__ == "__main__":
    main()