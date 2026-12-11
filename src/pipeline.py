"""Full rebuild from source documents: ingestion, then indexing."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import load_config
from src.indexing import IndexVerificationError, StaleIndexError, print_index_summary, run_indexing
from src.ingestion import DataValidationError, print_summary, run_ingestion

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.pipeline",
                                     description="Rebuild chunks and index from the source documents.")
    parser.add_argument("--rebuild", action="store_true", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    config_path = args.config.resolve()
    root = config_path.parent
    try:
        cfg = load_config(config_path)
        ingestion = run_ingestion(cfg, root, write=True)
        index_manifest = run_indexing(cfg, root)
    except (DataValidationError, StaleIndexError, IndexVerificationError, FileNotFoundError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 2

    print_summary(ingestion, sample_chunk_id=None)
    print()
    print_index_summary(index_manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())