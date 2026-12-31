import os
import re
import glob
import math
import requests
from collections import defaultdict
import openpyxl
from openpyxl import load_workbook, Workbook



# CONFIGURATION
API_URL = "http://127.0.0.1:8000/api/search"

SEARCH_TOP_K = 100
EVAL_K = 10

MODE = "hybrid"
USE_RERANKER = True
CANDIDATE_K = 100
CAPTURE_HOUR = None

OUTPUT_PATH = "evaluation_results_manual.xlsx"

# Excel columns (1-based)
KIS_ID_COL = 1       # Column A: KIS ID
GROUND_TRUTH_COL = 4 # Column D: Ground Truth


def normalize_kis_id(value):
    if value is None:
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value

# FIND EXCEL FILE
def find_excel_file():
    files = glob.glob("Query*.xlsx")

    if not files:
        files = glob.glob("*.xlsx")

    if not files:
        raise FileNotFoundError(
            "Cannot find Excel file containing KIS Ground Truth."
        )

    files = [
        f for f in files
        if "evaluation_results" not in f.lower()
    ]

    if not files:
        raise FileNotFoundError(
            "No suitable Excel file found."
        )

    print(f"Using Excel file: {files[0]}")

    return files[0]


# NORMALIZE IMAGE ID
def canonical_image_id(value):
    if value is None:
        return ""

    text = str(value).strip()

    # Example:
    # Batch1_08_843.jpg -> 08_843
    # 08_843.jpg        -> 08_843

    matches = re.findall(
        r"(?<!\d)(\d{2})_(\d+)(?!\d)",
        text
    )

    if matches:
        hour, image_id = matches[-1]
        return f"{hour}_{image_id}"

    text = text.replace("\\", "/")
    text = text.rsplit("/", 1)[-1]

    text = re.sub(
        r"\.(jpg|jpeg|png|webp)$",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text.strip()

# PARSE GROUND TRUTH
def parse_ground_truth_cell(value):
    """
    Parse Ground Truth cell.

    Supports:
        08_843
        08_843; 14_2836
        Batch1_08_843.jpg, Batch1_14_2836.jpg
        multiple lines
    """

    if value is None:
        return set()

    text = str(value).strip()

    if not text:
        return set()

    # Split by semicolon, comma, newline
    parts = re.split(r"[;,\n\r]+", text)

    ground_truth = set()

    for part in parts:
        image_id = canonical_image_id(part)

        if image_id:
            ground_truth.add(image_id)

    return ground_truth


# LOAD GROUND TRUTH FROM EXCEL

def load_kis_ground_truth(excel_path):

    wb = openpyxl.load_workbook(excel_path, data_only=True)

    if "KIS" in wb.sheetnames:
        ws = wb["KIS"]
    else:
        ws = wb.active

    kis_ground_truth = {}
    current_kis_id = None

    for row in range(2, ws.max_row + 1):

        id_value = ws.cell(row=row, column=KIS_ID_COL).value
        gt_value = ws.cell(row=row, column=GROUND_TRUTH_COL).value

        if id_value is not None and str(id_value).strip() != "":
            current_kis_id = normalize_kis_id(id_value)

            if current_kis_id not in kis_ground_truth:
                kis_ground_truth[current_kis_id] = set()

        if current_kis_id is not None and gt_value is not None:
            gt_images = parse_ground_truth_cell(gt_value)

            kis_ground_truth[current_kis_id].update(gt_images)

    wb.close()

    return kis_ground_truth

# GET RETRIEVED IMAGE IDS
def get_retrieved_ids(api_response):

    retrieved = []

    results = api_response.get("results", [])

    for item in results:

        value = (
            item.get("filename")
            or item.get("image_path")
            or item.get("image_url")
            or item.get("id")
        )

        if value is None:
            continue

        image_id = canonical_image_id(value)

        if image_id:
            retrieved.append(image_id)

    return retrieved


# EVALUATE ONE QUERY
def evaluate_one_query(
    retrieved,
    ground_truth,
    k=10
):
    # Top-K results
    top_k_ids = retrieved[:k]

    relevant_flags = [
        1 if image_id in ground_truth else 0
        for image_id in top_k_ids
    ]

    hits = sum(relevant_flags)

    # Precision@K
    precision_k = hits / k if k > 0 else 0.0

    # Recall@K
    recall_k = (
        hits / len(ground_truth)
        if ground_truth
        else 0.0
    )

    # AP - Average Precision over ALL reranked results
    running_hits = 0
    precision_sum = 0.0

    for rank, image_id in enumerate(
        retrieved,
        start=1
    ):
        if image_id in ground_truth:
            running_hits += 1
            precision_sum += running_hits / rank

    average_precision = (
        precision_sum / len(ground_truth)
        if ground_truth
        else 0.0
    )

    # RR - Reciprocal Rank over ALL reranked results
    reciprocal_rank = 0.0

    for rank, image_id in enumerate(
        retrieved,
        start=1
    ):
        if image_id in ground_truth:
            reciprocal_rank = 1.0 / rank
            break

    # nDCG@K
    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(
            relevant_flags,
            start=1
        )
    )

    ideal_hits = min(
        len(ground_truth),
        k
    )

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg_k = (
        dcg / idcg
        if idcg > 0
        else 0.0
    )

    return {
        "P@10": precision_k,
        "R@10": recall_k,
        "AP": average_precision,
        "RR": reciprocal_rank,
        "nDCG@10": ndcg_k,
        "Hits@10": hits,
        "GroundTruth_Count": len(ground_truth),
        "Retrieved_Count": len(retrieved),
        "Retrieved_Top10": top_k_ids,
        "Retrieved_All": retrieved,
        "GroundTruth": sorted(ground_truth)
    }

# SEARCH API

def search_dres(query, capture_hour=None, mode=None):

    payload = {
        "query": query,
        "mode": mode if mode is not None else MODE,
        "top_k": SEARCH_TOP_K,
        "candidate_k": CANDIDATE_K,
        "capture_hour": capture_hour,
        "use_reranker": USE_RERANKER
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=(10, 900)
    )

    response.raise_for_status()

    return response.json()

# SAVE RESULTS TO EXCEL
def save_results(results):

    wb = Workbook()

    ws = wb.active
    ws.title = "KIS_Detail"

    headers = [
        "KIS_ID",
        "Query",
        "GroundTruth_Count",
        "Retrieved_Count",
        "Hits@10",
        "P@10",
        "R@10",
        "AP",
        "RR",
        "nDCG@10",
        "Retrieved_Top10",
        "Retrieved_All",
        "GroundTruth"
    ]

    ws.append(headers)

    for item in results:
        ws.append([
            item["KIS_ID"],
            item["Query"],
            item["GroundTruth_Count"],
            item["Retrieved_Count"],
            item["Hits@10"],
            item["P@10"],
            item["R@10"],
            item["AP"],
            item["RR"],
            item["nDCG@10"],
            ", ".join(item["Retrieved_Top10"]),
            ", ".join(item["Retrieved_All"]),
            ", ".join(item["GroundTruth"])
        ])

    # --------------------------------------------------------
    # Summary sheet
    # --------------------------------------------------------

    summary = wb.create_sheet("Summary")

    summary.append([
        "Metric",
        "Value"
    ])

    metric_names = [
        "P@10",
        "R@10",
        "MAP",
        "MRR",
        "nDCG@10"
    ]

    for metric in metric_names:

        if metric == "MAP":
            values = [
                item["AP"]
                for item in results
            ]

        elif metric == "MRR":
            values = [
                item["RR"]
                for item in results
            ]

        else:
            values = [
                item[metric]
                for item in results
            ]

        average = (
            sum(values) / len(values)
            if values
            else 0.0
        )

        summary.append([
            metric,
            average
        ])

    summary.append([
        "Number of Queries",
        len(results)
    ])

    wb.save(OUTPUT_PATH)

    print(
        f"\nResults saved to: {OUTPUT_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MANUAL DRES EVALUATION")
    print("=" * 60)

    excel_path = find_excel_file()

    kis_ground_truths = load_kis_ground_truth(
        excel_path
    )

    print(
        f"Loaded {len(kis_ground_truths)} KIS Ground Truth IDs."
    )

    results = []

    while True:

        print("\n" + "=" * 60)

        query = input(
            "Enter English query (or 'exit' to finish): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Query cannot be empty.")
            continue
        # ----------------------------------------------------
        # Select Search Mode
        # ----------------------------------------------------

        print("\nSelect Search Mode:")
        print("1. Image-only")
        print("2. Hybrid")

        mode_input = input("Enter mode (1/2): ").strip()

        if mode_input == "1":
            selected_mode = "image"
        elif mode_input == "2":
            selected_mode = "hybrid"
        else:
            print("Invalid mode. Please enter 1 or 2.")
            continue

        kis_id_input = input("Enter KIS ID: ").strip()
        kis_id = normalize_kis_id(kis_id_input)

        if kis_id not in kis_ground_truths:
            print(f"No Ground Truth found for KIS ID {kis_id}.")
            print("Available KIS IDs:", list(kis_ground_truths.keys())[:20])
            continue

        ground_truth = kis_ground_truths[kis_id]

        hour_input = input(
            "Enter capture hour (0-23, Enter = all hours): "
        ).strip()

        if hour_input == "":
            capture_hour = None
        else:
            try:
                capture_hour = int(hour_input)

                if not 0 <= capture_hour <= 23:
                    print("Hour must be between 0 and 23.")
                    continue

            except ValueError:
                print("Invalid hour.")
                continue

        # KIS ID is normalized to string and already checked above.
        # Ground Truth has already been retrieved:
        # ground_truth = kis_ground_truths[kis_id]

        print(
            f"\nKIS ID: {kis_id}"
        )

        print(
            f"Ground Truth images: {len(ground_truth)}"
        )

        # Search
        print("\nSearching DRES...")

        try:

            api_response = search_dres(
                query,
                capture_hour=capture_hour,
                mode=selected_mode
            )

            retrieved = get_retrieved_ids(
                api_response
            )

        except requests.exceptions.Timeout:

            print(
                "API request timed out. Please try again."
            )

            continue

        except requests.exceptions.RequestException as e:

            print(
                f"API request failed: {e}"
            )

            continue

        if not retrieved:

            print(
                "No images returned by API."
            )

            continue

        # Evaluate
        metrics = evaluate_one_query(
            retrieved=retrieved,
            ground_truth=ground_truth,
            k=EVAL_K
        )

        print("\n" + "-" * 40)

        print("EVALUATION RESULTS")

        print("-" * 40)

        print(
            f"P@10     : {metrics['P@10']:.4f}"
        )

        print(
            f"R@10     : {metrics['R@10']:.4f}"
        )

        print(f"AP       : {metrics['AP']:.4f}")
        print(f"RR       : {metrics['RR']:.4f}")

        print(
            f"nDCG@10  : {metrics['nDCG@10']:.4f}"
        )

        print(
            f"Hits@10  : {metrics['Hits@10']}"
        )

        print("\nRetrieved Top-10:")

        for rank, image_id in enumerate(
            metrics["Retrieved_Top10"],
            start=1
        ):

            is_relevant = (
                image_id in ground_truth
            )

            status = (
                "RELEVANT"
                if is_relevant
                else "NOT RELEVANT"
            )

            print(
                f"{rank:02d}. {image_id} - {status}"
            )

        # ----------------------------------------------------
        # Store
        # ----------------------------------------------------

        result_item = {
            "KIS_ID": kis_id,
            "Query": query,
            **metrics
        }

        results.append(result_item)

        print(
            "\nQuery evaluation completed."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    if results:

        save_results(results)

    else:

        print(
            "\nNo evaluation results to save."
        )

    print(
        "\nEvaluation finished."
    )


if __name__ == "__main__":
    main()