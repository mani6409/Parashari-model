import logging
from pathlib import Path
from typing import Any, Dict, List

from app.schemas import ParsedRecord, ParserError

logger = logging.getLogger("parasharai.parser")

class JSONParser:
    """Parses raw JSON content and normalizes them into iterable ParsedRecords."""

    def parse_all(self, raw_datasets: Dict[str, Any]) -> List[ParsedRecord]:
        """Normalizes all loaded raw datasets into standardized records.
        
        Args:
            raw_datasets (Dict[str, Any]): Map of source filename to loaded content.
            
        Returns:
            List[ParsedRecord]: Standardized parsed records tagged with metadata.
            
        Raises:
            ParserError: If a dataset is of an unsupported raw structure.
        """
        parsed_records: List[ParsedRecord] = []

        for filename, content in raw_datasets.items():
            dataset_name = Path(filename).stem
            logger.info(f"Parsing dataset '{dataset_name}' from '{filename}'")

            try:
                records = self.normalize_content(content, dataset_name, filename)
                parsed_records.extend(records)
            except Exception as err:
                msg = f"Failed to parse dataset '{dataset_name}' from '{filename}': {err}"
                logger.error(msg)
                raise ParserError(msg) from err

        logger.info(f"Successfully parsed total of {len(parsed_records)} records")
        return parsed_records

    def normalize_content(self, content: Any, dataset_name: str, filename: str) -> List[ParsedRecord]:
        """Normalizes JSON lists, dicts, or nested objects into parsed records.
        
        Args:
            content (Any): The deserialized JSON content.
            dataset_name (str): Stem name of the dataset.
            filename (str): Name of the source file.
            
        Returns:
            List[ParsedRecord]: Normalized records.
        """
        records: List[ParsedRecord] = []

        if isinstance(content, list):
            logger.debug(f"Normalizing list-based JSON for '{dataset_name}' with {len(content)} items")
            for idx, item in enumerate(content):
                records.append(
                    ParsedRecord(
                        dataset_name=dataset_name,
                        source_filename=filename,
                        record_number=idx + 1,
                        raw_data=item
                    )
                )
        elif isinstance(content, dict):
            logger.debug(f"Normalizing dict-based JSON for '{dataset_name}' as a single record")
            # For objects/dictionaries (e.g. discounts, institute_info), treat the dictionary 
            # itself as a single coherent record (record number 1)
            records.append(
                ParsedRecord(
                    dataset_name=dataset_name,
                    source_filename=filename,
                    record_number=1,
                    raw_data=content
                )
            )
        else:
            raise ParserError(
                f"Unsupported raw data root type: {type(content)}. Must be list or dict."
            )

        return records
