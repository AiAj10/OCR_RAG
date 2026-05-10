"""OCR extraction using PaddleOCR for PDFs and images."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PageResult:
    page_number: int
    text: str
    confidence: float = 0.0
    raw_blocks: list[dict] = field(default_factory=list)


@dataclass
class OCRResult:
    file_path: str
    pages: list[PageResult]
    total_pages: int
    doc_type: str = ""

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"--- Page {p.page_number} ---\n{p.text}" for p in self.pages if p.text.strip()
        )


class OCRProcessor:
    """
    PaddleOCR-based processor.

    Converts PDFs → images per page → runs OCR → returns structured OCRResult.
    Falls back to pdfplumber text extraction when a page has selectable text,
    then overlays PaddleOCR for pages with embedded images/tables.
    """

    def __init__(self, lang: str = "en", use_textline_orientation: bool = True):
        self._lang = lang
        self._use_textline_orientation = use_textline_orientation
        self._ocr = None       # lazy-loaded
        self._pdf2image = None # lazy-loaded

    # ------------------------------------------------------------------
    # Lazy init (keeps import-time cost low)
    # ------------------------------------------------------------------

    def _get_ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                # New PaddleOCR API: use_gpu and use_angle_cls removed.
                # device auto-selects CPU when no GPU is present.
                self._ocr = PaddleOCR(
                    lang=self._lang,
                    use_textline_orientation=self._use_textline_orientation,
                )
            except ImportError as e:
                raise ImportError(
                    "PaddleOCR is required. Install with: pip install paddleocr paddlepaddle"
                ) from e
        return self._ocr

    def _get_pdf2image(self):
        if self._pdf2image is None:
            try:
                import pdf2image
                self._pdf2image = pdf2image
            except ImportError as e:
                raise ImportError(
                    "pdf2image is required. Install with: pip install pdf2image"
                ) from e
        return self._pdf2image

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_file(self, file_path: str | Path) -> OCRResult:
        path = Path(file_path)
        suffix = path.suffix.lower()
        logger.info("OCR processing: %s", path.name)

        if suffix == ".pdf":
            pages = self._process_pdf(path)
        elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
            pages = [self._process_image_page(str(path), page_num=1)]
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        return OCRResult(
            file_path=str(path),
            pages=pages,
            total_pages=len(pages),
            doc_type=suffix.lstrip("."),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_pdf(self, path: Path) -> list[PageResult]:
        pdf2image = self._get_pdf2image()

        # Convert PDF pages to PIL images at 200 DPI for good OCR quality
        try:
            images = pdf2image.convert_from_path(str(path), dpi=200)
        except Exception as e:
            logger.error("pdf2image failed for %s: %s", path.name, e)
            # Attempt pdfplumber fallback
            return self._fallback_pdfplumber(path)

        results = []
        for i, img in enumerate(images, start=1):
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                img.save(tmp.name, "PNG")
                tmp_path = tmp.name
            try:
                page_result = self._process_image_page(tmp_path, page_num=i)
            finally:
                os.unlink(tmp_path)
            results.append(page_result)

        return results

    def _process_image_page(self, image_path: str, page_num: int) -> PageResult:
        ocr = self._get_ocr()
        try:
            # New API returns a list of OCRResult objects (one per image input)
            results = ocr.ocr(image_path)
        except Exception as e:
            logger.warning("PaddleOCR failed on page %d: %s", page_num, e)
            return PageResult(page_number=page_num, text="", confidence=0.0)

        if not results:
            return PageResult(page_number=page_num, text="", confidence=0.0)

        lines = []
        confidences = []
        raw_blocks = []

        for res in results:
            # Each res is an OCRResult dict-like object with rec_texts / rec_scores / rec_polys
            try:
                texts = res["rec_texts"]
                scores = res["rec_scores"]
                polys = res["rec_polys"]
            except (KeyError, TypeError):
                continue

            for text, score, poly in zip(texts, scores, polys):
                if not text:
                    continue
                box = poly.tolist() if hasattr(poly, "tolist") else poly
                lines.append(text)
                confidences.append(float(score))
                raw_blocks.append({"box": box, "text": text, "confidence": float(score)})

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return PageResult(
            page_number=page_num,
            text="\n".join(lines),
            confidence=avg_conf,
            raw_blocks=raw_blocks,
        )

    def _fallback_pdfplumber(self, path: Path) -> list[PageResult]:
        """Extract selectable text from PDF as fallback when pdf2image fails."""
        try:
            import pdfplumber
            results = []
            with pdfplumber.open(str(path)) as pdf:
                for i, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    results.append(PageResult(page_number=i, text=text, confidence=1.0))
            return results
        except ImportError:
            logger.error("pdfplumber not installed; install with: pip install pdfplumber")
            return []
        except Exception as e:
            logger.error("pdfplumber fallback failed: %s", e)
            return []
