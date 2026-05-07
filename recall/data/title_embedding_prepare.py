import numpy as np
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch
from common.model_resolver import ensure_model_downloaded

# Configuration - Update these paths to your actual file locations
CORPUS_PATH = "data/corpus.jsonl"  # Path to your product corpus JSONL file
EMB_SAVE_DIR = "recall/data/embeddings"   # Directory to save generated embeddings
MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # BGE model
MODEL_PATH = f"./model/{MODEL_NAME}"  # Path to the BGE model

def load_item_texts(path: str, max_doc: int = None) -> list:
    """
    Load and preprocess product texts from corpus JSONL file.
    Extracts the item_title field and constructs clean text strings.
    
    Args:
        path: Path to the corpus JSONL file
        max_doc: Optional maximum number of documents to load (None = load all)
        
    Returns:
        List of processed product texts (item titles)
    """
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Stop loading if max document limit is reached
            if max_doc and len(texts) >= max_doc:
                break
                
            line = line.strip()
            if not line:
                continue
                
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Skip malformed JSON lines
                continue

            # Extract item title (primary text field)
            title = obj.get("item_title", "") or ""

            # Keep only non-empty text components
            parts = [p for p in [title] if p]
            if not parts:
                continue

            # Combine components into final text string
            text = " ".join(parts)
            texts.append(text)

    return texts


# Main execution flow
print("Preparing product texts...")
item_texts = load_item_texts(CORPUS_PATH)
print(f"Number of valid items loaded: {len(item_texts)}")
print("Example texts (first 5):", item_texts[:5])

# Initialize embedding model (BGE small Chinese v1.5 for Chinese text)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

try:
    # First try: Load directly from HuggingFace or local cache
    print(f"Attempting to load model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    print("✅ Model loaded successfully (direct)")
except Exception as e:
    # Fallback: Download from ModelScope (MagicHub) and load locally
    print(f"❌ Direct load failed, starting download from ModelScope: {str(e)}")

    # Download model to specified directory
    model_path = ensure_model_downloaded(
        MODEL_NAME,
        local_dir=MODEL_PATH,
    )

    # Load model from local path
    model = SentenceTransformer(model_path, device=device)
    print("✅ Model downloaded and loaded from ModelScope")


print("Ready for text encoding...")

# Generate embeddings for product texts
embeddings = model.encode(
    item_texts,
    batch_size=256,
    show_progress_bar=True,
)

# Verify embedding dimensions
print(f"Embedding generation complete. Shape: {embeddings.shape}")

# Save embeddings to disk
os.makedirs(EMB_SAVE_DIR, exist_ok=True)
embedding_filename = f"{EMB_SAVE_DIR}/item_emb_{embeddings.shape[1]}.npy"
np.save(embedding_filename, embeddings)

print(f"Embeddings saved to: {embedding_filename}")
print("All processing completed successfully.")
