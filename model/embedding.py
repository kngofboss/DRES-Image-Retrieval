
import sys
import torch
import numpy as np

from core.config import (
    QWEN_REPO,
    EMBEDDING_MODEL,
    EMBED_INSTRUCTION
)

sys.path.insert(0, str(QWEN_REPO))

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder


class QwenEmbedding:

    def __init__(self):

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        dtype = (
            torch.float16
            if self.device == "cuda"
            else torch.float32
        )

        self.model = Qwen3VLEmbedder(
            model_name_or_path=EMBEDDING_MODEL,
            torch_dtype=dtype
        )

    @staticmethod
    def to_numpy(vectors):

        # Handle PyTorch Tensor
        if isinstance(vectors, torch.Tensor):

            vectors = (
                vectors.detach()
                .float()
                .cpu()
                .numpy()
            )

        # Handle list of PyTorch Tensors
        elif isinstance(vectors, list):

            converted = []

            for vector in vectors:

                if isinstance(vector, torch.Tensor):

                    vector = (
                        vector.detach()
                        .float()
                        .cpu()
                        .numpy()
                    )

                converted.append(
                    np.asarray(vector, dtype=np.float32)
                )

            vectors = np.stack(converted)

        else:

            vectors = np.asarray(
                vectors,
                dtype=np.float32
            )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        return vectors

    @staticmethod
    def normalize(vectors):

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        return vectors / np.maximum(norms, 1e-12)

    @torch.inference_mode()
    def encode_text(self, text):

        inputs = [{
            "text": text,
            "instruction": EMBED_INSTRUCTION
        }]

        vectors = self.model.process(inputs)

        vectors = self.to_numpy(vectors)

        return self.normalize(vectors)

    @torch.inference_mode()
    def encode_image(self, image_path):

        inputs = [{
            "image": str(image_path)
        }]

        vectors = self.model.process(inputs)

        vectors = self.to_numpy(vectors)

        return self.normalize(vectors)

    @torch.inference_mode()
    def encode_images(self, image_paths):

        inputs = [
            {"image": str(path)}
            for path in image_paths
        ]

        vectors = self.model.process(inputs)

        vectors = self.to_numpy(vectors)

        return self.normalize(vectors)



