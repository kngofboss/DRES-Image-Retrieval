
from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists,
    weights=None,
    k=60
):

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores = defaultdict(float)

    for weight, ranked_list in zip(
        weights,
        ranked_lists
    ):

        for rank, frame_id in enumerate(
            ranked_list,
            start=1
        ):

            scores[frame_id] += (
                weight / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
