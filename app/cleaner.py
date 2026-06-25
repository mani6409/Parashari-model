import logging
import re
import unicodedata
from typing import List

from app.schemas import Chunk, CleanerError

logger = logging.getLogger("parasharai.cleaner")

class DocumentCleaner:
    """Cleans document chunks by normalizing unicode, whitespaces, and newlines.
    
    Preserves structural and semantic elements like markdown headings, punctuation, 
    lists, numbers, URLs, and emails. Never modifies the chunk metadata.
    """

    def clean_chunk(self, chunk: Chunk) -> Chunk:
        """Cleans a single Chunk's text and returns a new Chunk object.
        
        Args:
            chunk (Chunk): The Chunk object to clean.
            
        Returns:
            Chunk: A new Chunk object with cleaned text.
            
        Raises:
            CleanerError: If the input is not a Chunk instance or contains invalid data.
        """
        if not isinstance(chunk, Chunk):
            raise CleanerError(f"Input must be a Chunk object, got {type(chunk)}")
        if not isinstance(chunk.text, str):
            raise CleanerError(f"Chunk text must be a string, got {type(chunk.text)}")

        try:
            logger.debug(f"Cleaning chunk ID: {chunk.chunk_id}")
            text = chunk.text
            
            # Step 1: Normalize unicode to NFKC
            text = self.normalize_unicode(text)
            
            # Step 2: Remove non-printable control characters (except newline and tab)
            text = self.remove_control_characters(text)
            
            # Step 3: Standardize newlines (CRLF -> LF) and merge excessive blank lines
            text = self.normalize_newlines(text)
            
            # Step 4: Normalize spacing within lines, preserve leading indentation for formatting
            text = self.normalize_whitespace(text)
            
            # Create a brand new Chunk with the cleaned text and original metadata
            return Chunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                text=text,
                metadata=chunk.metadata.copy()  # Ensure metadata dict is a fresh copy
            )
        except Exception as e:
            msg = f"Failed to clean chunk '{chunk.chunk_id}': {e}"
            logger.error(msg)
            raise CleanerError(msg) from e

    def clean_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Cleans a list of Chunk objects.
        
        Args:
            chunks (List[Chunk]): The list of Chunk objects to clean.
            
        Returns:
            List[Chunk]: A new list of cleaned Chunk objects.
            
        Raises:
            CleanerError: If the input is not a list or contains invalid elements.
        """
        if not isinstance(chunks, list):
            raise CleanerError(f"Input must be a list of Chunk objects, got {type(chunks)}")
            
        cleaned_list: List[Chunk] = []
        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                raise CleanerError(f"Element at index {idx} is not a Chunk object, got {type(chunk)}")
            cleaned_list.append(self.clean_chunk(chunk))
            
        logger.info(f"Cleaned {len(cleaned_list)} chunks successfully.")
        return cleaned_list

    def normalize_unicode(self, text: str) -> str:
        """Normalizes Unicode characters using NFKC normalization."""
        if not isinstance(text, str):
            raise CleanerError("Input text must be a string")
        return unicodedata.normalize("NFKC", text)

    def remove_control_characters(self, text: str) -> str:
        """Removes ASCII control characters except tab and newline."""
        if not isinstance(text, str):
            raise CleanerError("Input text must be a string")
        # Keep tab (9) and newline (10) and carriage return (13) temporarily for newline cleaning.
        # Remove all other characters below code point 32 and character DEL (127)
        return "".join(
            c for c in text 
            if not (ord(c) < 32 and c not in ("\t", "\n", "\r")) and ord(c) != 127
        )

    def normalize_newlines(self, text: str) -> str:
        """Converts CRLF and CR to LF and merges three or more consecutive newlines to two newlines."""
        if not isinstance(text, str):
            raise CleanerError("Input text must be a string")
        # Convert CRLF (\r\n) and CR (\r) to LF (\n)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Replace 3 or more consecutive newlines with 2 newlines (preserves at most one blank line)
        return re.sub(r"\n{3,}", "\n\n", text)

    def normalize_whitespace(self, text: str) -> str:
        """Normalizes spaces within lines and strips trailing whitespaces.
        
        Preserves leading whitespace/indentation to support lists and markdown format.
        """
        if not isinstance(text, str):
            raise CleanerError("Input text must be a string")
        
        cleaned_lines: List[str] = []
        for line in text.split("\n"):
            # If the line is purely whitespace, just append empty string
            if not line.strip():
                cleaned_lines.append("")
                continue
                
            # Count leading spaces or tabs to preserve list and header indentation
            leading_match = re.match(r"^([ \t]*)", line)
            leading_space = leading_match.group(1) if leading_match else ""
            
            # Extract content portion and strip trailing spaces
            content = line[len(leading_space):].rstrip()
            
            # Collapse any sequence of spaces/tabs containing a tab to a single tab
            content = re.sub(r"[ \t]*\t[ \t]*", "\t", content)
            
            # Collapse multiple spaces to a single space
            content = re.sub(r" {2,}", " ", content)
            
            normalized_line = leading_space + content
            cleaned_lines.append(normalized_line.rstrip())
            
        return "\n".join(cleaned_lines).strip()
