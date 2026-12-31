
import json
import faiss
import re
import torch

from core.config import (
    INDEX_DIR,
    DATA_DIR,
    CANDIDATE_K,
    TOP_K
)

from database.metadata import get_frames_by_ids

from model.embedding import QwenEmbedding
from model.reranker import QwenReranker

from services.fusion import reciprocal_rank_fusion
def extract_capture_hour(frame_id):
    match = re.search(r"_(\d{2})_\d+$", frame_id)

    if match:
        return int(match.group(1))

    return None


class RetrievalEngine:

    def __init__(self):

        self.embedding = None
        self.reranker = None

        self.indexes = {}
        self.index_ids = {}

        self.load_indexes()

    def load_embedding(self):

        if self.embedding is None:
            self.embedding = QwenEmbedding()

        return self.embedding

    def load_indexes(self):

        names = [
            "image",
            "caption",
            "object"
        ]

        for name in names:

            index_path = INDEX_DIR / f"{name}.index"
            ids_path = INDEX_DIR / f"{name}_ids.json"

            if not index_path.exists():
                continue

            if not ids_path.exists():
                continue

            index = faiss.read_index(
                str(index_path)
            )

            with open(ids_path, encoding="utf-8") as file:
                ids = json.load(file)

            if index.ntotal != len(ids):
                raise RuntimeError(
                    f"{name} index and IDs do not match"
                )

            self.indexes[name] = index
            self.index_ids[name] = ids

    def search_branch(
            self,
            branch,
            query_vector,
            candidate_k,
            capture_hour=None
    ):

        if branch not in self.indexes:
            return []

        index = self.indexes[branch]
        ids = self.index_ids[branch]

        # Có bộ lọc giờ: tìm toàn bộ index để không bỏ sót
        if capture_hour is not None:
            search_k = index.ntotal
        else:
            search_k = min(candidate_k, index.ntotal)

        scores, positions = index.search(
            query_vector,
            search_k
        )

        results = []

        for score, position in zip(
                scores[0],
                positions[0]
        ):

            if position < 0:
                continue

            frame_id = ids[position]

            # Metadata filtering
            if capture_hour is not None:

                hour = extract_capture_hour(frame_id)

                if hour != capture_hour:
                    continue

            results.append({
                "frame_id": frame_id,
                "similarity": float(score)
            })

        return results[:candidate_k]

    def search(
            self,
            query,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            use_reranker=False,
            capture_hour=None,
            mode="image"
    ):

        # 1. Validate mode
        if mode not in ("image", "hybrid"):
            raise ValueError(
                "mode must be 'image' or 'hybrid'"
            )

        if not self.indexes:
            raise RuntimeError(
                "FAISS indexes not found. Build indexes first."
            )

        # 2. Chọn các nhánh tìm kiếm
        if mode == "image":
            branches = ["image"]
            weights = [1.0]

        else:
            branches = [
                "image",
                "caption",
                "object"
            ]

            weights = [1.0, 0.8, 0.7]

        # 3. Kiểm tra index
        missing = [
            name for name in branches
            if name not in self.indexes
        ]

        if missing:
            raise RuntimeError(
                f"Missing indexes: {missing}"
            )

        # 4. Encode query
        model = self.load_embedding()
        query_vector = model.encode_text(query)

        # 5. Tìm kiếm trên từng nhánh
        branch_results = {}

        for branch in branches:
            branch_results[branch] = self.search_branch(
                branch=branch,
                query_vector=query_vector,
                candidate_k=candidate_k,
                capture_hour=capture_hour
            )

        # 6. Chuẩn bị ranked lists
        ranked_lists = [
            [
                item["frame_id"]
                for item in branch_results[branch]
            ]
            for branch in branches
        ]

        # 7. Weighted RRF
        fused = reciprocal_rank_fusion(
            ranked_lists=ranked_lists,
            weights=weights,
            k=60
        )

        candidate_ids = [
            frame_id
            for frame_id, score in fused
        ][:candidate_k]

        # 8. Lấy metadata
        metadata = get_frames_by_ids(candidate_ids)

        fusion_scores = dict(fused)

        # 9. Lưu similarity từng nhánh
        branch_scores = {}

        for branch, results in branch_results.items():
            branch_scores[branch] = {
                item["frame_id"]: item["similarity"]
                for item in results
            }

        # 10. Ghép kết quả
        candidates = []

        for frame_id in candidate_ids:

            frame = metadata.get(frame_id)

            if frame is None:
                continue

            frame["rrf_score"] = fusion_scores[frame_id]

            frame["image_similarity"] = (
                branch_scores.get("image", {}).get(
                    frame_id, 0.0
                )
            )

            if mode == "hybrid":
                frame["caption_similarity"] = (
                    branch_scores.get("caption", {}).get(
                        frame_id, 0.0
                    )
                )

                frame["object_similarity"] = (
                    branch_scores.get("object", {}).get(
                        frame_id, 0.0
                    )
                )

            frame["image_url"] = (
                    "/images/" +
                    frame["image_path"].replace("\\", "/")
            )

            candidates.append(frame)

        # 11. Reranker
        reranked = False

        if use_reranker and candidates:

            if self.reranker is None:
                self.reranker = QwenReranker()

            # Chỉ giữ ảnh có Image Cosine Similarity > 0
            eligible_candidates = [
                frame for frame in candidates
                if frame.get("image_similarity", 0.0) > 0
            ]

            # Số ảnh rerank bằng Top-K, nhưng không vượt quá số ảnh hợp lệ
            rerank_pool_size = min(top_k, len(eligible_candidates))

            rerank_pool = eligible_candidates[:rerank_pool_size]

            documents = []

            for frame in rerank_pool:
                document_text = (
                    f"Caption: {frame.get('caption') or ''}\n"
                    f"Objects: {frame.get('objects') or ''}\n"
                    f"Actions: {frame.get('actions') or ''}\n"
                    f"Attributes: {frame.get('attributes') or ''}"
                )

                documents.append({
                    "image": str(DATA_DIR / frame["image_path"]),
                    "text": document_text
                })

            if rerank_pool:

                scores = self.reranker.rerank(query, documents)

                for frame, score in zip(rerank_pool, scores):

                    if isinstance(score, (list, tuple)):
                        score = score[0]

                    if isinstance(score, torch.Tensor):
                        score = score.item()

                    frame["reranker_score"] = float(score)

                rerank_pool.sort(
                    key=lambda x: x["reranker_score"],
                    reverse=True
                )

                reranked_ids = {
                    frame["frame_id"] for frame in rerank_pool
                }

                # Giữ các ảnh không được rerank ở phía sau
                remaining_candidates = [
                    frame for frame in candidates
                    if frame["frame_id"] not in reranked_ids
                ]

                candidates = rerank_pool + remaining_candidates

                reranked = True

        # 12. Response
        return {
            "query": query,
            "mode": mode,
            "count": min(top_k, len(candidates)),
            "candidate_count": len(candidate_ids),
            "reranked": reranked,
            "results": candidates[:top_k]
        }


retrieval_engine = RetrievalEngine()
