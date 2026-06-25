import unittest
from pathlib import Path
from unittest.mock import patch, mock_open

from app.schemas import Document, Chunk, ParsedRecord, LoaderError, ParserError, FormatterError, ChunkerError, CleanerError
from app.loader import JSONLoader
from app.parser import JSONParser
from app.formatter import DocumentFormatter
from app.chunker import TextChunker
from app.cleaner import DocumentCleaner

class TestIngestionPipeline(unittest.TestCase):

    # =====================================================================
    # Loader Tests
    # =====================================================================
    def test_loader_invalid_directory(self):
        loader = JSONLoader(raw_dir=Path("/non/existent/dir"))
        with self.assertRaises(LoaderError):
            loader.scan_and_load()

    @patch("app.loader.Path.exists")
    @patch("app.loader.Path.is_dir")
    @patch("app.loader.Path.iterdir")
    def test_loader_scans_and_loads_valid_files(self, mock_iterdir, mock_is_dir, mock_exists):
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        
        file1 = Path("data.json")
        file2 = Path(".hidden.json")  # Hidden file
        file3 = Path("data.txt")       # Unsupported extension
        
        mock_iterdir.return_value = [file1, file2, file3]
        
        # Mock opening and reading of data.json
        with patch("builtins.open", mock_open(read_data='{"key": "value"}')) as mocked_file:
            # Mock Path properties for the test
            with patch.object(Path, "is_file", return_value=True):
                loader = JSONLoader()
                result = loader.scan_and_load()
                
                self.assertIn("data.json", result)
                self.assertEqual(result["data.json"], {"key": "value"})
                self.assertNotIn(".hidden.json", result)
                self.assertNotIn("data.txt", result)

    # =====================================================================
    # Parser Tests
    # =====================================================================
    def test_parser_normalizes_list(self):
        parser = JSONParser()
        raw_data = {"test.json": [{"name": "A"}, {"name": "B"}]}
        
        records = parser.parse_all(raw_data)
        self.assertEqual(len(records), 2)
        
        self.assertEqual(records[0].dataset_name, "test")
        self.assertEqual(records[0].source_filename, "test.json")
        self.assertEqual(records[0].record_number, 1)
        self.assertEqual(records[0].raw_data, {"name": "A"})
        
        self.assertEqual(records[1].record_number, 2)
        self.assertEqual(records[1].raw_data, {"name": "B"})

    def test_parser_normalizes_dict(self):
        parser = JSONParser()
        raw_data = {"info.json": {"title": "Main Info", "stats": [1, 2]}}
        
        records = parser.parse_all(raw_data)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].dataset_name, "info")
        self.assertEqual(records[0].record_number, 1)
        self.assertEqual(records[0].raw_data["title"], "Main Info")

    def test_parser_unsupported_root_raises_error(self):
        parser = JSONParser()
        raw_data = {"invalid.json": "just a string"}
        
        with self.assertRaises(ParserError):
            parser.parse_all(raw_data)

    # =====================================================================
    # Formatter Tests
    # =====================================================================
    def test_formatter_dynamic_dispatch_success(self):
        formatter = DocumentFormatter()
        
        # Test FAQ formatting
        faq_record = ParsedRecord(
            dataset_name="faqs",
            source_filename="faqs.json",
            record_number=1,
            raw_data={
                "faq_key": "test_q",
                "category": "support",
                "question": "How to test?",
                "answer": "Run pytest.",
                "answer_type": "static"
            }
        )
        
        doc = formatter.format(faq_record)
        self.assertIsInstance(doc, Document)
        self.assertEqual(doc.id, "faq_test_q")
        self.assertIn("FAQ Question: How to test?", doc.text)
        self.assertIn("Answer: Run pytest.", doc.text)
        self.assertEqual(doc.metadata["faq_key"], "test_q")
        self.assertEqual(doc.metadata["document_type"], "faq")

    def test_formatter_missing_required_key_raises_error(self):
        formatter = DocumentFormatter()
        # FAQ record missing 'faq_key'
        bad_record = ParsedRecord(
            dataset_name="faqs",
            source_filename="faqs.json",
            record_number=1,
            raw_data={"question": "What happens?"}
        )
        with self.assertRaises(FormatterError):
            formatter.format(bad_record)

    # =====================================================================
    # Chunker Tests
    # =====================================================================
    def test_chunker_basic_splitting(self):
        doc = Document(
            id="test_doc",
            title="Test Doc",
            text="Word1 Word2 Word3 Word4 Word5",
            source="test.json",
            document_type="test",
            metadata={"meta_key": "meta_val"}
        )
        
        # Setup chunker with small chunk size so it splits
        chunker = TextChunker(chunk_size=12, chunk_overlap=5)
        chunks = chunker.chunk_document(doc)
        
        self.assertGreater(len(chunks), 1)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.document_id, "test_doc")
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.metadata["meta_key"], "meta_val")
            self.assertEqual(chunk.metadata["chunk_id"], f"test_doc_chunk_{idx}")
            
            # Words shouldn't be split (no fragments like 'Wor')
            # They should be full words
            for word in chunk.text.split():
                self.assertTrue(word in ["Word1", "Word2", "Word3", "Word4", "Word5"])

    def test_chunker_invalid_configs(self):
        with self.assertRaises(ChunkerError):
            TextChunker(chunk_size=-1)
        with self.assertRaises(ChunkerError):
            TextChunker(chunk_size=10, chunk_overlap=10)

    # =====================================================================
    # Cleaner Tests
    # =====================================================================
    def test_cleaner_normalizes_unicode_and_whitespace(self):
        cleaner = DocumentCleaner()
        
        # Test Unicode normalization (NFKC) and duplicate blank lines (normalize_newlines)
        text = "Hello\u2115 World!\r\n\r\n\r\nThis is\t  a test.  \r\n"
        # \u2115 is double-struck N, normalizes to N.
        # \r\n\r\n\r\n should become \n\n.
        # \t  should preserve \t but collapse extra space.
        
        chunk = Chunk(
            chunk_id="test_c1",
            document_id="doc1",
            chunk_index=0,
            text=text,
            metadata={"source": "faq"}
        )
        
        cleaned = cleaner.clean_chunk(chunk)
        self.assertEqual(cleaned.chunk_id, chunk.chunk_id)
        self.assertEqual(cleaned.document_id, chunk.document_id)
        self.assertEqual(cleaned.chunk_index, chunk.chunk_index)
        self.assertEqual(cleaned.metadata, chunk.metadata)  # Metadata unmodified
        
        expected_text = "HelloN World!\n\nThis is\ta test."
        self.assertEqual(cleaned.text, expected_text)

    def test_cleaner_preserves_structural_elements(self):
        cleaner = DocumentCleaner()
        
        # Structure elements: markdown header, punctuation, list, numbers, urls, emails
        text = (
            "# Main Heading\n"
            "- List item 1: info@example.com\n"
            "- List item 2: https://astrobharatai.com\n"
            "Result: 100% placement."
        )
        
        chunk = Chunk(
            chunk_id="test_c2",
            document_id="doc1",
            chunk_index=1,
            text=text,
            metadata={}
        )
        
        cleaned = cleaner.clean_chunk(chunk)
        self.assertEqual(cleaned.text, text)  # Clean text should preserve everything intact

    def test_cleaner_removes_ascii_controls_except_tab_newline(self):
        cleaner = DocumentCleaner()
        # NUL (0), SOH (1), BEL (7), BS (8) should be removed, while \t (9) and \n (10) are kept.
        raw_text = "Line1\x00\x07\x08\n\tLine2\x1b"
        cleaned_text = cleaner.remove_control_characters(raw_text)
        self.assertEqual(cleaned_text, "Line1\n\tLine2")

    def test_cleaner_raises_errors_for_invalid_input(self):
        cleaner = DocumentCleaner()
        
        with self.assertRaises(CleanerError):
            cleaner.clean_chunk("not-a-chunk-object")
            
        with self.assertRaises(CleanerError):
            cleaner.clean_chunks("not-a-list-object")

if __name__ == "__main__":
    unittest.main()
