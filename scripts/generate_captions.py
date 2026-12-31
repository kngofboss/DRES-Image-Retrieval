
import gc
import argparse
import json
import torch

from tqdm import tqdm

from core.config import DATA_DIR

from database.metadata import (
    get_all_frames,
    update_caption
)

from model.caption import QwenCaptioner


def is_valid_caption(frame):

    caption = frame["caption"]

    if not caption or not str(caption).strip():
        return False

    # Check whether caption is still stored as JSON.
    try:
        data = json.loads(caption)

        if isinstance(data, dict):
            return False

    except (json.JSONDecodeError, TypeError):
        pass

    return True


def has_complete_metadata(frame):

    caption = frame["caption"]

    if not caption or not str(caption).strip():
        return False

    objects = frame["objects"]
    actions = frame["actions"]
    attributes = frame["attributes"]

    try:
        objects = json.loads(objects) if isinstance(objects, str) else objects
        actions = json.loads(actions) if isinstance(actions, str) else actions
        attributes = json.loads(attributes) if isinstance(attributes, str) else attributes

    except (json.JSONDecodeError, TypeError):
        return False

    return (
        isinstance(objects, list)
        and isinstance(actions, list)
        and isinstance(attributes, list)
    )


def should_process(frame, mode):

    if mode == "all":
        return True

    if mode == "missing":
        return not frame["caption"]

    if mode == "invalid":
        return (
            not is_valid_caption(frame)
            or not has_complete_metadata(frame)
        )

    return False


def main():

    parser = argparse.ArgumentParser(
        description="Generate image captions for DRES dataset"
    )

    parser.add_argument(
        "--mode",
        choices=["all", "missing", "invalid"],
        default="missing",
        help="all: regenerate everything; missing: process empty captions; invalid: process invalid metadata"
    )

    args = parser.parse_args()

    frames = get_all_frames()

    selected_frames = [
        frame for frame in frames
        if should_process(frame, args.mode)
    ]

    print(f"Total images: {len(frames)}")
    print(f"Selected images: {len(selected_frames)}")
    print(f"Mode: {args.mode}")

    if not selected_frames:
        print("No images need processing.")
        return

    captioner = QwenCaptioner()

    success = 0
    failed = 0

    try:

        for frame in tqdm(
            selected_frames,
            desc="Generating captions"
        ):

            image_path = DATA_DIR / frame["image_path"]

            try:

                result = captioner.generate(image_path)

                # Do not overwrite database with an empty result.
                if not result["caption"].strip():
                    failed += 1

                    print(
                        f"\nEmpty caption: {frame['frame_id']}"
                    )

                    continue

                update_caption(
                    frame["frame_id"],
                    result["caption"],
                    result["objects"],
                    result["actions"],
                    result["attributes"]
                )

                success += 1

            except Exception as error:

                failed += 1

                print(
                    f"\nError {frame['frame_id']}: {error}"
                )

    finally:

        del captioner

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nCAPTION GENERATION COMPLETED")
    print(f"Successful: {success}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()

