import sys
import torch
import time
from core.config import (
    QWEN_REPO,
    RERANKER_MODEL,
    RERANK_INSTRUCTION
)

sys.path.insert(0, str(QWEN_REPO))

from src.models.qwen3_vl_reranker import Qwen3VLReranker


class QwenReranker:

    def __init__(self):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        self.model = Qwen3VLReranker(
            model_name_or_path=RERANKER_MODEL,
            torch_dtype=torch.float16
        )

        print("Reranker loaded on GPU:", torch.cuda.get_device_name(0))

    @torch.inference_mode()
    def rerank(self, query, documents):

        start = time.perf_counter()

        print("Documents:", len(documents))

        inputs = {
            "instruction": RERANK_INSTRUCTION,
            "query": {"text": query},
            "documents": documents
        }

        scores = self.model.process(inputs)

        if isinstance(scores, torch.Tensor):
            scores = scores.detach().float().cpu().numpy()

        scores = scores.tolist() if hasattr(scores, "tolist") else scores

        elapsed = time.perf_counter() - start

        print(f"Rerank time: {elapsed:.2f}s")
        print(f"Time per image: {elapsed / len(documents):.2f}s")

        return scores
