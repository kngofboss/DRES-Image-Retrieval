
import argparse

from services.index_builder import build_index


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["all", "image", "caption", "object"],
        default="all"
    )

    args = parser.parse_args()

    build_index(mode=args.mode)

