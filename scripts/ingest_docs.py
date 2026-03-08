#!/usr/bin/env python
import argparse
import logging
from app.config import settings
from app.ingestion.loader import run_unstructured_ingest, collect_json_files
from app.ingestion.indexer import create_weaviate_client, reset_schema, index_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest documents into Weaviate.")
    parser.add_argument("--input",
                        default=settings.input_dir,
                        help="Input folder with raw documents")
    parser.add_argument("--output",
                        default=settings.output_dir,
                        help="Output folder for processed JSON")
    parser.add_argument("--processes",
                        type=int,
                        default=2,
                        help="Number of ingest processes")
    parser.add_argument("--reset",
                        action="store_true",
                        help="Reset Weaviate schema before indexing")
    args = parser.parse_args()

    # Step 1: Run unstructured-ingest
    run_unstructured_ingest(args.input, args.output, args.processes)

    # Step 2: Collect JSON files
    json_files = collect_json_files(args.output)

    # Step 3: Connect to Weaviate
    client = create_weaviate_client()

    # Step 4: Reset schema if requested
    if args.reset:
        reset_schema(client)

    # Step 5: Index documents
    index_documents(
        client,
        json_files,
        chunk_under_n_chars=settings.chunk_under_n_chars,
        chunk_new_after_n_chars=settings.chunk_new_after_n_chars,
    )


if __name__ == "__main__":
    main()
