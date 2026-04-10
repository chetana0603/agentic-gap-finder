from __future__ import annotations

import json

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.pipelines.query_pipeline import QueryPipeline


def run_query(query: str) -> dict:
    config = load_config("config/config.yaml")
    logger = get_logger("query_pipeline", config["paths"]["logs"])

    pipeline = QueryPipeline(config=config, logger=logger)
    try:
        result = pipeline.run(query)
    finally:
        pipeline.close()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result