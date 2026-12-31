
import json
import argparse
import faiss
import numpy as np

from tqdm import tqdm

from core.config import DATA_DIR, INDEX_DIR
from database.metadata import get_all_frames
from model.embedding import QwenEmbedding


def build_image_index(model, frames):

    image_vectors = []
    image_ids = []

    for frame in tqdm(frames, desc="Image embedding"):

        image_path = DATA_DIR / frame["image_path"]

        if not image_path.exists():
            continue

        try:
            vector = model.encode_image(image_path)
            image_vectors.append(vector[0])
            image_ids.append(frame["frame_id"])

        except Exception as error:
            print(f"Failed: {frame['frame_id']}: {error}")

    if not image_vectors:
        raise RuntimeError("No image vectors generated.")

    matrix = np.asarray(image_vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    faiss.write_index(index, str(INDEX_DIR / "image.index"))

    with open(INDEX_DIR / "image_ids.json", "w", encoding="utf-8") as file:
        json.dump(image_ids, file, ensure_ascii=False)

    print("Image index:", index.ntotal)


def build_caption_index(model, frames):

    captions = []
    caption_ids = []

    for frame in frames:

        caption = frame.get("caption")

        if isinstance(caption, str) and caption.strip():
            captions.append(caption)
            caption_ids.append(frame["frame_id"])

    if not captions:
        print("No captions found.")
        return

    caption_vectors = []

    for caption in tqdm(captions, desc="Caption embedding"):
        vector = model.encode_text(caption)
        caption_vectors.append(vector[0])

    matrix = np.asarray(caption_vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    faiss.write_index(index, str(INDEX_DIR / "caption.index"))

    with open(INDEX_DIR / "caption_ids.json", "w", encoding="utf-8") as file:
        json.dump(caption_ids, file, ensure_ascii=False)

    print("Caption index:", index.ntotal)


def build_object_index(model, frames):

    object_texts = []
    object_ids = []

    for frame in frames:

        try:
            objects = json.loads(frame.get("objects") or "[]")
            actions = json.loads(frame.get("actions") or "[]")
            attributes = json.loads(frame.get("attributes") or "[]")

        except (json.JSONDecodeError, TypeError):
            continue

        description = (
            "Objects: " + ", ".join(objects) + ". "
            "Actions: " + ", ".join(actions) + ". "
            "Attributes: " + ", ".join(attributes)
        )

        if any((objects, actions, attributes)):
            object_texts.append(description)
            object_ids.append(frame["frame_id"])

    if not object_texts:
        print("No object metadata found.")
        return

    object_vectors = []

    for description in tqdm(object_texts, desc="Object embedding"):
        vector = model.encode_text(description)
        object_vectors.append(vector[0])

    matrix = np.asarray(object_vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    faiss.write_index(index, str(INDEX_DIR / "object.index"))

    with open(INDEX_DIR / "object_ids.json", "w", encoding="utf-8") as file:
        json.dump(object_ids, file, ensure_ascii=False)

    print("Object index:", index.ntotal)


def build_index(mode="all"):

    frames = get_all_frames()

    if not frames:
        raise RuntimeError("Metadata is empty. Build metadata first.")

    if mode == "image":
        model = QwenEmbedding()
        build_image_index(model, frames)

    elif mode == "caption":
        model = QwenEmbedding()
        build_caption_index(model, frames)
        build_object_index(model, frames)

    elif mode == "all":
        model = QwenEmbedding()
        build_image_index(model, frames)
        build_caption_index(model, frames)
        build_object_index(model, frames)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    print("INDEX BUILD COMPLETED")





