import logging
from typing import List

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.schemas import Chunk, ChunkerError, Document

logger = logging.getLogger("parasharai.chunker")

class TextChunker:
    """Chunks document text into word-boundary-aligned segments with overlap."""

    def __init__(
        self, 
        chunk_size: int = DEFAULT_CHUNK_SIZE, 
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    ) -> None:
        """Initializes the chunker with target chunk size and overlap configurations.
        
        Args:
            chunk_size (int): Target maximum character length of a chunk.
            chunk_overlap (int): Target overlap character length between successive chunks.
            
        Raises:
            ChunkerError: If configuration values are invalid.
        """
        if chunk_size <= 0:
            raise ChunkerError(f"Chunk size must be greater than 0, got {chunk_size}")
        if chunk_overlap < 0:
            raise ChunkerError(f"Chunk overlap cannot be negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ChunkerError(
                f"Chunk overlap ({chunk_overlap}) must be less than chunk size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Splits a single document's text into word-aware chunks.
        
        Metadata is fully preserved and augmented with chunk specifics.
        
        Args:
            document (Document): The source document to split.
            
        Returns:
            List[Chunk]: The resulting list of Chunk dataclass objects.
        """
        text = document.text.strip()
        if not text:
            logger.warning(f"Document '{document.id}' contains empty text. No chunks created.")
            return []

        # If the entire text fits within one chunk size, return it as a single chunk
        if len(text) <= self.chunk_size:
            chunk_id = f"{document.id}_chunk_0"
            chunk_meta = document.metadata.copy()
            chunk_meta.update({
                "chunk_id": chunk_id,
                "chunk_index": 0,
                "parent_document_id": document.id
            })
            return [
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    chunk_index=0,
                    text=text,
                    metadata=chunk_meta
                )
            ]

        # Split text into words (handles spaces, tabs, and newlines as delimiters)
        words = text.split()
        if not words:
            return []

        chunks_text: List[str] = []
        current_chunk_words: List[str] = []
        current_len = 0

        for word in words:
            word_len = len(word)
            
            # Estimate length of next chunk addition (including separating space if not empty)
            added_len = word_len + (1 if current_chunk_words else 0)

            # If adding this word exceeds our target chunk size
            if current_len + added_len > self.chunk_size:
                if current_chunk_words:
                    # Finalize current chunk
                    chunks_text.append(" ".join(current_chunk_words))
                    
                    # Backtrack to build the overlapping segment
                    overlap_words: List[str] = []
                    overlap_len = 0
                    for w in reversed(current_chunk_words):
                        w_len = len(w)
                        w_added = w_len + (1 if overlap_words else 0)
                        if overlap_len + w_added > self.chunk_overlap:
                            break
                        overlap_words.insert(0, w)
                        overlap_len += w_added
                        
                    current_chunk_words = overlap_words
                    current_len = overlap_len
                
                # Check if the word now fits with the overlap. 
                # If not, and we have an active overlap, yield the overlap and start fresh.
                added_len_with_overlap = word_len + (1 if current_chunk_words else 0)
                if current_len + added_len_with_overlap > self.chunk_size:
                    if current_chunk_words:
                        chunks_text.append(" ".join(current_chunk_words))
                        current_chunk_words = []
                        current_len = 0
                        
                    # If a single word itself exceeds the chunk size, we are forced to yield it on its own
                    if word_len > self.chunk_size:
                        chunks_text.append(word)
                        continue

            current_chunk_words.append(word)
            current_len += (1 if len(current_chunk_words) > 1 else 0) + word_len

        # Append any remaining words as the final chunk
        if current_chunk_words:
            chunks_text.append(" ".join(current_chunk_words))

        # Convert finalized text segments to Chunk objects
        chunks: List[Chunk] = []
        for idx, chunk_str in enumerate(chunks_text):
            chunk_id = f"{document.id}_chunk_{idx}"
            chunk_meta = document.metadata.copy()
            chunk_meta.update({
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "parent_document_id": document.id
            })
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_str,
                    metadata=chunk_meta
                )
            )

        logger.debug(f"Document '{document.id}' split into {len(chunks)} chunks.")
        return chunks

    def chunk_all(self, documents: List[Document]) -> List[Chunk]:
        """Helper to chunk a collection of documents.
        
        Args:
            documents (List[Document]): Documents to split.
            
        Returns:
            List[Chunk]: Consolidated list of all resulting chunks.
        """
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        logger.info(f"Chunked {len(documents)} documents into {len(all_chunks)} total chunks.")
        return all_chunks
