from __future__ import annotations

import argparse

from app.build_index import main as build_index_main
from app.query import run_query


def main() -> None:
    parser = argparse.ArgumentParser(description="Research Gap Agent")
    parser.add_argument("--mode", choices=["index", "query"], required=True)
    parser.add_argument("--query", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "index":
        build_index_main()

    elif args.mode == "query":
        if not args.query:
            raise ValueError("Please provide --query when using --mode query")
        run_query(args.query)


if __name__ == "__main__":
    main()