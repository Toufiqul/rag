from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from docling.document_converter import DocumentConverter


class DocumentProcessor:
    """Handles document loading and chunking for TXT and PDF files."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", ", ", " ", ""],
        )
        # Initialize Docling converter for PDFs
        self.pdf_converter = DocumentConverter()
    
    def load_text_file(self, file_path: str | Path) -> str:
        """Load content from a text file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return path.read_text(encoding="utf-8")
    
    def load_pdf_file(self, file_path: str | Path) -> str:
        """Load content from a PDF file using Docling."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Convert PDF to document
        result = self.pdf_converter.convert(str(path))
        
        # Export to markdown for clean text extraction
        return result.document.export_to_markdown()
    
    def load_file(self, file_path: str | Path) -> str:
        """Load content from a file (auto-detect type)."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix == ".txt":
            return self.load_text_file(path)
        elif suffix == ".pdf":
            return self.load_pdf_file(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Supported: .txt, .pdf")
    
    def load_directory(self, dir_path: str | Path) -> list[tuple[str, str]]:
        """Load all .txt and .pdf files from a directory."""
        path = Path(dir_path)
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")
        
        files = []
        for file_path in path.iterdir():
            if file_path.suffix.lower() in [".txt", ".pdf"]:
                try:
                    content = self.load_file(file_path)
                    files.append((file_path.name, content))
                except Exception as e:
                    print(f"Warning: Failed to load {file_path.name}: {e}")
        return files
    
    def chunk_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """Split text into chunks with metadata."""
        metadata = metadata or {}
        chunks = self.splitter.split_text(text)
        return [
            Document(
                page_content=chunk,
                metadata={**metadata, "chunk_index": i}
            )
            for i, chunk in enumerate(chunks)
        ]
    
    def process_file(self, file_path: str | Path) -> list[Document]:
        """Load and chunk a single file (txt or pdf)."""
        path = Path(file_path)
        content = self.load_file(path)
        return self.chunk_text(content, metadata={"source": path.name})
    
    def process_directory(self, dir_path: str | Path) -> list[Document]:
        """Load and chunk all supported files in a directory."""
        files = self.load_directory(dir_path)
        all_docs = []
        for filename, content in files:
            docs = self.chunk_text(content, metadata={"source": filename})
            all_docs.extend(docs)
        return all_docs
    
    def process_text(self, text: str, source_name: str = "uploaded") -> list[Document]:
        """Process raw text content."""
        return self.chunk_text(text, metadata={"source": source_name})
    
    def process_pdf_bytes(self, pdf_bytes: bytes, source_name: str = "uploaded.pdf") -> list[Document]:
        """Process PDF from bytes (for file uploads)."""
        import tempfile
        
        # Write bytes to temp file for Docling
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        
        try:
            content = self.load_pdf_file(tmp_path)
            return self.chunk_text(content, metadata={"source": source_name})
        finally:
            # Cleanup temp file
            Path(tmp_path).unlink(missing_ok=True)