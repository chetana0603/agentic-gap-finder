from __future__ import annotations

from src.utils.config import load_config, ensure_project_dirs
from src.utils.logger import get_logger
from src.pipelines.indexing_pipeline import IndexingPipeline


def main() -> None:
    config = load_config("config/config.yaml")
    ensure_project_dirs(config)

    logger = get_logger("build_index", config["paths"]["logs"])
    pipeline = IndexingPipeline(config=config, logger=logger)

    result = pipeline.run()

    logger.info("Finished indexing.")
    logger.info("Run summary: %s", result)


if __name__ == "__main__":
    main()