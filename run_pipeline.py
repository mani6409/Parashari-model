import dataclasses
import json
import logging
import shutil
from pathlib import Path
from typing import List

from app.config import BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, setup_directories
from app.schemas import ParashariError, Document, Chunk
from app.loader import JSONLoader
from app.parser import JSONParser
from app.formatter import DocumentFormatter
from app.chunker import TextChunker
from app.cleaner import DocumentCleaner

# Configure pipeline logging
logger = logging.getLogger("parasharai.pipeline")

def copy_raw_data() -> None:
    """Copies JSON files from workspace 'dataset/' to the configured 'data/raw/' directory."""
    source_dir = BASE_DIR / "dataset"
    if not source_dir.exists():
        logger.warning(f"Source dataset directory '{source_dir}' not found. Cannot copy files automatically.")
        return

    logger.info(f"Copying raw dataset files from '{source_dir}' to '{RAW_DATA_DIR}'...")
    copied_count = 0
    for file_path in source_dir.glob("*.json"):
        dest_path = RAW_DATA_DIR / file_path.name
        try:
            shutil.copy2(file_path, dest_path)
            logger.debug(f"Copied: {file_path.name} -> {dest_path}")
            copied_count += 1
        except Exception as e:
            logger.error(f"Failed to copy file '{file_path.name}': {e}")
            raise

    logger.info(f"Successfully copied {copied_count} dataset files to '{RAW_DATA_DIR}'")

def run() -> None:
    """Executes the ingestion pipeline end-to-end."""
    logger.info("Starting ParashariAI Data Ingestion Pipeline...")

    try:
        # Step 0: Ensure directories are set up and copy data
        setup_directories()
        copy_raw_data()

        # Step 1: Loading
        logger.info("--- Step 1: Loading Raw Data ---")
        loader = JSONLoader()
        raw_datasets = loader.scan_and_load()
        logger.info(f"Loaded {len(raw_datasets)} files.")

        # Step 2: Parsing
        logger.info("--- Step 2: Parsing & Normalization ---")
        parser = JSONParser()
        parsed_records = parser.parse_all(raw_datasets)
        logger.info(f"Parsed {len(parsed_records)} records.")

        # Step 3: Formatting
        logger.info("--- Step 3: Formatting into Natural Language Documents ---")
        formatter = DocumentFormatter()
        documents: List[Document] = []
        for record in parsed_records:
            doc = formatter.format(record)
            documents.append(doc)
        logger.info(f"Formatted {len(documents)} documents.")

        # Step 4: Chunking
        logger.info("--- Step 4: Chunking Document Texts ---")
        chunker = TextChunker()
        raw_chunks = chunker.chunk_all(documents)
        logger.info(f"Generated {len(raw_chunks)} raw chunks.")

        # Step 5: Cleaning Chunks
        logger.info("--- Step 5: Cleaning Chunks for Semantic Embeddings ---")
        cleaner = DocumentCleaner()
        chunks = cleaner.clean_chunks(raw_chunks)
        logger.info(f"Cleaned {len(chunks)} chunks successfully.")

        # Step 6: Save processed chunks for downstream vector database
        output_file = PROCESSED_DATA_DIR / "chunks.json"
        logger.info(f"Saving processed chunks to '{output_file}'...")
        
        # Serialize chunks as list of dicts
        chunks_data = [dataclasses.asdict(c) for c in chunks]
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(chunks_data)} chunks to JSON.")

        # Print detailed statistics
        print("\n" + "="*50)
        print("PARASHARI AI INGESTION PIPELINE RUN SUMMARY")
        print("="*50)
        print(f"1. Raw JSON Files Loaded:     {len(raw_datasets)}")
        print(f"2. Normalized Records Parsed: {len(parsed_records)}")
        print(f"3. AI Documents Formatted:    {len(documents)}")
        print(f"4. Raw Chunks Generated:      {len(raw_chunks)}")
        print(f"5. Cleaned Chunks Prepared:   {len(chunks)}")
        print(f"6. Processed Outputs Saved:   {output_file}")
        print("="*50)

        # Print a sample verification chunk
        if chunks:
            sample_chunk = chunks[0]
            print("\nSAMPLE VERIFICATION CHUNK:")
            print("-" * 50)
            print(f"Chunk ID:   {sample_chunk.chunk_id}")
            print(f"Parent ID:  {sample_chunk.document_id}")
            print(f"Index:      {sample_chunk.chunk_index}")
            print("Metadata:")
            for k, v in sample_chunk.metadata.items():
                print(f"  {k}: {v}")
            print("\nText Content (First 150 chars):")
            print(f"{sample_chunk.text[:150]}...")
            print("-" * 50)

    except ParashariError as pe:
        logger.critical(f"Ingestion Pipeline failed due to internal pipeline error: {pe}", exc_info=True)
        raise SystemExit(1)
    except Exception as e:
        logger.critical(f"Ingestion Pipeline failed due to an unexpected error: {e}", exc_info=True)
        raise SystemExit(1)

if __name__ == "__main__":
    run()
