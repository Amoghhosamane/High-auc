import os
import hashlib
import pickle
import concurrent.futures
from typing import List, Dict, Any
import fitz
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pytesseract
from PIL import Image
import pandas as pd
import json

try:
    from docling.document_converter import DocumentConverter
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

# --- Disk Cache for parsed PDFs ----------------------------------------------
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".parse_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def _file_hash(file_path: str) -> str:
    """MD5 hash of file content for cache keying."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def _cache_path(file_hash: str) -> str:
    return os.path.join(CACHE_DIR, f"{file_hash}.pkl")

class PageDetector:
    @staticmethod
    def get_actual_page(page_obj, fallback_idx: int) -> str:
        """
        Scans top and bottom lines for physical page numbers.
        """
        text = page_obj.get_text().strip()
        lines = text.split('\n')
        # Check top 3 and bottom 3 lines
        candidates = lines[:3] + lines[-3:]
        
        import re
        for line in candidates:
            # Matches "Page 5", "p. 5", "- 5 -", or just "5" at end/start
            match = re.search(r'(?i)(?:page|p\.)?\s*(\d+)', line.strip())
            if match:
                num = match.group(1)
                # Simple sanity check: page numbers are usually small integers
                if 1 <= int(num) <= 2000:
                    return num
        return str(fallback_idx)

def enhance_for_ocr(pil_image):
    """Applies computer vision filters to boost OCR accuracy."""
    import cv2
    import numpy as np
    from PIL import Image
    
    # Convert PIL to CV2 grayscale
    img = cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    
    # 1. Denoising
    denoised = cv2.fastNlMeansDenoising(img, h=10)
    
    # 2. Adaptive Thresholding for crisp text
    thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    return Image.fromarray(thresh)

class DocumentProcessor:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        # Smaller chunks -> fewer tokens in context -> faster Groq inference
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    # --- PDF: parallel page extraction + disk cache ---------------------------
    def _extract_page(self, args):
        """Extract a single page - runs in a thread pool."""
        # Note: fitz is not thread-safe for the same Document.
        # It's better to open the doc inside the worker or process sequentially.
        pass

    def parse_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        # 1. Check disk cache first
        fhash = _file_hash(file_path)
        cp = _cache_path(fhash)
        if os.path.exists(cp):
            with open(cp, "rb") as f:
                return pickle.load(f)

        # 2. Parse with PyMuPDF + Page Detection
        doc_name = os.path.basename(file_path)
        pages = []
        try:
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text().strip()
                
                # Check for OCR if text is suspicious/too short
                if len(text) < 20: 
                    try:
                        # Extract page as image for OCR
                        pix = page.get_pixmap(dpi=200)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        enhanced_img = enhance_for_ocr(img)
                        text = pytesseract.image_to_string(enhanced_img).strip()
                    except:
                        pass

                if text:
                    # Use PageDetector for accurate printed page numbers
                    actual_page = PageDetector.get_actual_page(page, page_num + 1)
                    pages.append({
                        "text": text,
                        "metadata": {"doc_name": doc_name, "page_number": actual_page}
                    })
        except Exception as e:
            print(f"Error parsing PDF {file_path}: {e}")

        # 3. Cache result
        with open(cp, "wb") as f:
            pickle.dump(pages, f)

        return pages

    # --- TXT / DOCX (unchanged, fast already) ---------------------------------
    def parse_txt(self, file_path: str) -> List[Dict[str, Any]]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="utf-16") as f:
                text = f.read()
        return [{"text": text, "metadata": {"doc_name": os.path.basename(file_path), "page_number": 1}}]

    def parse_docx(self, file_path: str) -> List[Dict[str, Any]]:
        doc = Document(file_path)
        text = "\n".join(p.text for p in doc.paragraphs)
        return [{"text": text, "metadata": {"doc_name": os.path.basename(file_path), "page_number": 1}}]

    def parse_image(self, file_path: str) -> List[Dict[str, Any]]:
        try:
            img = Image.open(file_path)
            # Apply enhancement before OCR
            enhanced_img = enhance_for_ocr(img)
            text = pytesseract.image_to_string(enhanced_img)
            return [{"text": text, "metadata": {"doc_name": os.path.basename(file_path), "page_number": 1}}]
        except Exception as e:
            print(f"Error parsing image {file_path}: {e}")
            return []

    def parse_csv(self, file_path: str) -> List[Dict[str, Any]]:
        try:
            df = pd.read_csv(file_path)
            # Convert first few rows to text for indexing
            text = df.to_string(index=False)
            return [{"text": text, "metadata": {"doc_name": os.path.basename(file_path), "page_number": 1}}]
        except Exception as e:
            print(f"Error parsing CSV {file_path}: {e}")
            return []

    def parse_with_docling(self, file_path: str) -> List[Dict[str, Any]]:
        """High-fidelity ingestion using IBM's Docling (if available)."""
        if not DOCLING_AVAILABLE:
            print("Docling not installed, falling back to basic parsing.")
            return self.process_file_basic(file_path)
        
        try:
            converter = DocumentConverter()
            result = converter.convert(file_path)
            # Export to markdown for better structure preservation
            text = result.document.export_to_markdown()
            return [{"text": text, "metadata": {"doc_name": os.path.basename(file_path), "page_number": 1, "method": "docling"}}]
        except Exception as e:
            print(f"Docling error on {file_path}: {e}")
            return []

    # --- Per-file processing --------------------------------------------------
    def process_file_basic(self, file_path: str) -> List[Dict[str, Any]]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            documents = self.parse_pdf(file_path)
        elif ext == ".txt":
            documents = self.parse_txt(file_path)
        elif ext == ".docx":
            documents = self.parse_docx(file_path)
        elif ext in [".jpg", ".jpeg", ".png"]:
            documents = self.parse_image(file_path)
        elif ext == ".csv":
            documents = self.parse_csv(file_path)
        else:
            return []

    def process_file(self, file_path: str, use_docling: bool = False) -> List[Dict[str, Any]]:
        if use_docling and DOCLING_AVAILABLE:
            documents = self.parse_with_docling(file_path)
        else:
            documents = self.process_file_basic(file_path)

        chunks = []
        for doc in documents:
            sub_chunks = self.text_splitter.create_documents(
                [doc["text"]], metadatas=[doc["metadata"]]
            )
            for i, chunk in enumerate(sub_chunks):
                chunk.metadata["chunk_id"] = i
                chunks.append({"text": chunk.page_content, "metadata": chunk.metadata})
        return chunks

    # --- Folder: parallel file processing -------------------------------------
    def process_folder(self, folder_path: str) -> List[Dict[str, Any]]:
        file_paths = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                file_paths.append(os.path.join(root, file))

        all_chunks = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(self.process_file, fp): fp for fp in file_paths}
            for future in concurrent.futures.as_completed(futures):
                try:
                    all_chunks.extend(future.result())
                except Exception as e:
                    print(f"Error processing {futures[future]}: {e}")
        return all_chunks
