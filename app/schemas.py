from dataclasses import dataclass, field
from typing import Any, Dict, List

# =====================================================================
# Custom Exceptions
# =====================================================================

class ParashariError(Exception):
    """Base exception for all Parashari AI ingestion pipeline errors."""
    pass

class LoaderError(ParashariError):
    """Exception raised during file loading or scanning."""
    pass

class ParserError(ParashariError):
    """Exception raised during raw content parsing or normalization."""
    pass

class FormatterError(ParashariError):
    """Exception raised during record formatting into documents."""
    pass

class ChunkerError(ParashariError):
    """Exception raised during document text chunking."""
    pass

class CleanerError(ParashariError):
    """Exception raised during chunk text cleaning."""
    pass


# =====================================================================
# Dataclasses
# =====================================================================

@dataclass(frozen=True)
class Document:
    """Represents a standardized document ready for formatting/chunking.
    
    Fields:
        id: Unique identifier for the document.
        title: Descriptive title of the document.
        text: Natural language textual content.
        source: Source file or origin of the document data.
        document_type: Category/type of the document (e.g., 'course', 'faq').
        metadata: Domain-specific key-value pairs preserved for RAG queries.
    """
    id: str
    title: str
    text: str
    source: str
    document_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Represents a text chunk derived from a parent Document.
    
    Fields:
        chunk_id: Unique identifier for this specific chunk.
        document_id: Reference to the parent Document.id.
        chunk_index: 0-based position index within the parent document.
        text: The segment of text.
        metadata: Copy of parent metadata with chunk info augmented.
    """
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationResult:
    """Stores the output of JSON syntax and structure validation.
    
    Fields:
        valid: True if validation succeeded with no errors.
        errors: Descriptions of syntax or validation failures.
        warnings: Warnings that do not fail loading but note issues.
    """
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedRecord:
    """Represents a normalized intermediate record after raw JSON parsing.
    
    Fields:
        dataset_name: Name of the dataset (e.g., 'courses', 'faqs').
        source_filename: Filename from which this record originated.
        record_number: 1-based sequential number in the source file.
        raw_data: The deserialized data payload for this specific record.
    """
    dataset_name: str
    source_filename: str
    record_number: int
    raw_data: Any
