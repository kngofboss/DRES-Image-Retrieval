
from pathlib import Path
import os
import torch

# Project
BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BASE_DIR.parent

# Dataset
DATA_DIR = PROJECT_DIR / "data"

# Storage
STORAGE_DIR = BASE_DIR / "storage"
INDEX_DIR = STORAGE_DIR / "indexes"
METADATA_DIR = STORAGE_DIR / "metadata"

DB_PATH = METADATA_DIR / "dres.db"

# Models
EMBEDDING_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
CAPTION_GEN_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"


# Official Qwen implementation
QWEN_REPO = BASE_DIR / "vendor" / "Qwen3-VL-Embedding"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# RTX 4060 8GB: process one image at a time
EMBED_BATCH_SIZE = 1
RERANK_BATCH_SIZE = 1

# Retrieval
CANDIDATE_K = 100
TOP_K = 10
RERANK_POOL_SIZE = TOP_K

# RRF
RRF_K = 60

# Search instruction
EMBED_INSTRUCTION = (
    "Retrieve images relevant to the user's description. "
    "Match people, clothing, objects, actions, spatial relations, "
    "scene context and interactions."
)

# Reranker instruction
RERANK_INSTRUCTION = (
    "Determine whether the image matches the user's query. "
    "Pay close attention to people, clothing, objects, actions, "
    "spatial relations and interactions. "
    "Do not reward images that only match the general scene."
)

for directory in [INDEX_DIR, METADATA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

