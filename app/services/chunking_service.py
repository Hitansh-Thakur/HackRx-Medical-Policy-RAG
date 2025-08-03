import re
from typing import List, Union
from semantic_text_splitter import TextSplitter
from app.models.schemas import ProcessedChunk, ChunkMetadata
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


class ChunkingService:
    def __init__(self):
        self.chunk_size = settings.MAX_CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        self.min_chunk_size = settings.MIN_CHUNK_SIZE

        logger.info(
            f"Initialized chunking service - Size: {self.chunk_size}, Overlap: {self.chunk_overlap}"
        )

    def create_chunks(self, data: Union[str, List], document_id: str = "") -> List[ProcessedChunk]:
        """Create chunks from text or structured data with enhanced processing"""
        if isinstance(data, str):
            if not data.strip():
                logger.warning("Empty text provided")
                return []
        else:
            if not data:
                logger.warning("Empty structured data provided")
                return []

        chunks = self.detect_headings_and_chunk_structured(data, document_id)

        if not chunks:
            logger.warning("No chunks created from data")
            return []

        logger.info(
            f"Successfully created {len(chunks)} ProcessedChunk objects")
        return chunks

    def detect_headings_and_chunk_structured(
        self, data: Union[str, List[dict]], document_id: str = ""
    ) -> List[ProcessedChunk]:
        """Detect headings using font size / bold style / section number, chunk section-wise."""
        
        # Handle plain text input
        if isinstance(data, str):
            return self._chunk_plain_text(data, document_id)

        structured_pages = data
        logger.info(
            f"Starting structured chunking for {len(structured_pages)} pages (document: {document_id})"
        )

        # Find body font size
        font_sizes = [
            el["font_size"]
            for page in structured_pages
            for el in page["elements"]
            if el["type"] == "text"
        ]
        body_font_size = max(
            set(font_sizes), key=font_sizes.count) if font_sizes else 10
        logger.info(f"Detected body font size: {body_font_size}")

        # Patterns for different heading types
        level1_patterns = [
            re.compile(r"^\d+(\s+|\.)(?!\d).+"),           # 1 Intro, 1. Intro
            re.compile(r"^Section\s+[A-Z]\)\s*.+", re.IGNORECASE),  # Section A) Heading
            re.compile(r"^[A-Z]\)\s*.+"),                   # A) Heading
            re.compile(r"^SECTION\s+[IVX]+\s*.+", re.IGNORECASE),   # SECTION I, SECTION II
            re.compile(r"^Chapter\s+\d+\s*.+", re.IGNORECASE),      # Chapter 1
            re.compile(r"^Part\s+[IVX]+\s*.+", re.IGNORECASE),      # Part I, Part II
        ]
        
        numbered_heading_patterns = [
            re.compile(r"^\d+(\.\d+)*\s+.+$"),             # 1.1 Subheading, 1.1.1 Sub-sub
            re.compile(r"^[a-z]\)\s*.+"),                   # a) sub heading
            re.compile(r"^\([a-z]\)\s*.+"),                 # (a) sub heading
            re.compile(r"^\([ivx]+\)\s*.+"),                # (i) roman numeral
            re.compile(r"^[ivx]+\)\s*.+"),                  # i) roman numeral
        ]

        sections = []
        current_level1 = "Introduction"
        current_section = {
            "heading": "Introduction",
            "content": "",
            "page": 1,
            "level1": current_level1
        }
        headings_detected = 0

        for page in structured_pages:
            page_num = page.get("page", 1)
            logger.debug(
                f"Processing page {page_num} with {len(page['elements'])} elements")
            for el in page["elements"]:
                if el["type"] == "text":
                    text = el["text"].strip()
                    
                    # Check if it's a numbered heading (any pattern)
                    is_numbered_heading = el["is_bold"] and any(
                        pattern.match(text) for pattern in numbered_heading_patterns
                    )
                    
                    # Check if it's a level 1 heading (any pattern) BUT with strict formatting requirements
                    matches_level1_pattern = any(
                        pattern.match(text) for pattern in level1_patterns
                    )
                    
                    # Level 1 heading MUST have at least one of: larger font, bold, or ALL CAPS
                    has_level1_formatting = (
                        el["font_size"] > body_font_size + 0.5 or  # Larger font
                        el["is_bold"] or                           # Bold text
                        text.isupper()                             # ALL CAPS
                    )
                    
                    is_level1_heading = matches_level1_pattern and has_level1_formatting
                    
                    # Enhanced heading detection criteria
                    is_heading = (
                        # Font-based detection
                        el["font_size"] > body_font_size + 0.5 or
                        # Bold text detection
                        el["is_bold"] or
                        # Pattern-based detection
                        is_numbered_heading or
                        is_level1_heading or
                        # Additional heuristics (but not for level1)
                        self._is_heading_by_content(text) or
                        self._is_heading_by_formatting(text, el)
                    )

                    if is_heading:
                        # Update current level1 ONLY if this is a level1 heading with proper formatting
                        if is_level1_heading:
                            current_level1 = text
                            logger.debug(f"Updated Level 1: '{text}' (font: {el['font_size']}, bold: {el['is_bold']}, caps: {text.isupper()})")

                        if current_section["content"].strip():
                            sections.append(current_section)

                        current_section = {
                            "heading": text,
                            "content": "",
                            "page": page_num,
                            "level1": current_level1
                        }
                        headings_detected += 1
                        logger.debug(
                            f"Detected heading: '{text[:50]}...' "
                            f"(font: {el['font_size']}, bold: {el['is_bold']}, page: {page_num}, level1: {is_level1_heading})"
                        )
                    else:
                        current_section["content"] += el["text"] + "\n"

                elif el["type"] == "table":
                    current_section["content"] += f"\n[TABLE DATA]: {el['text']}\n"
                    logger.info(
                        f"Added table data to section '{current_section['heading']}' on page {page_num}"
                    )

        if current_section["content"].strip():
            sections.append(current_section)

        logger.info(
            f"Detected {headings_detected} headings, created {len(sections)} sections")

        # Chunk section-wise
        splitter = TextSplitter(capacity=self.chunk_size,
                                overlap=self.chunk_overlap)
        processed_chunks = []
        chunk_index = 0

        for sec in sections:
            section_chunks = list(splitter.chunks(sec["content"]))
            logger.debug(
                f"Section '{sec['heading'][:30]}...' split into {len(section_chunks)} chunks"
            )

            for chunk_text in section_chunks:
                if len(chunk_text.strip()) < self.min_chunk_size:
                    continue

                # Prepend headings for LLM context
                chunk_with_context = (
                    f"This section is under : {sec['level1']}\n"
                    f"This sub section is : {sec['heading']}\n\n"
                    f"{chunk_text}"
                )

                metadata = ChunkMetadata(
                    section=sec["level1"],        # Top-level section
                    sub_section=sec["heading"],   # Current sub-section
                    page=sec["page"],
                    document_id=document_id,
                    chunk_index=chunk_index
                )

                processed_chunk = ProcessedChunk(
                    text=chunk_with_context,
                    metadata=metadata
                )

                processed_chunks.append(processed_chunk)
                chunk_index += 1

        logger.info(
            f"Created {len(processed_chunks)} ProcessedChunk objects from structured data "
            f"(document: {document_id})"
            # print all chunks for debugging
        )
        for chunk in processed_chunks:
            logger.info(
                f"ProcessedChunk (document: {document_id}, index: {chunk.metadata.chunk_index}): {chunk.text[:500]}...")

        return processed_chunks

    def _is_heading_by_content(self, text: str) -> bool:
        """Detect headings based on content patterns and keywords"""
        text_lower = text.lower().strip()
        
        # Common heading keywords
        heading_keywords = [
            'preamble', 'overview', 'summary', 'definitions',
            'terms', 'conditions', 'coverage', 'benefits', 'exclusions',
            'limitations', 'claims', 'procedures', 'policy', 'general',
            'special', 'additional', 'optional', 'mandatory', 'schedule',
            'annexure', 'appendix', 'table', 'list', 'declarations',
            'insuring agreement', 'endorsements', 'duties', 'notice',
            'premium', 'renewal', 'termination', 'cancellation', 'insurer',
            'insured', 'liability', 'deductible', 'payment', 'loss',
            'settlement', 'subrogation', 'arbitration', 'dispute',
            'territory', 'period', 'effective date', 'expiry date',
            'contact', 'complaints', 'grievance', 'warranty', 'representation',
            'fraud', 'misrepresentation', 'policyholder', 'agent', 'broker'
        ]
        
        # Check if text starts with common heading words
        for keyword in heading_keywords:
            if keyword in text_lower:
                return True
        
        # Check for title case (most words capitalized)
        if len(text.split()) <= 10:  # Only for shorter texts
            words = text.split()
            capitalized_words = sum(1 for word in words if word and word[0].isupper())
            if len(words) > 1 and capitalized_words / len(words) >= 0.6:
                return True
        
        return False

    def _is_heading_by_formatting(self, text: str, element: dict) -> bool:
        """Detect headings based on formatting clues"""
        text = text.strip()
        
        # Very short text (likely a heading)
        if 2 <= len(text) <= 60 and not text.endswith('.'):
            return True
        
        # Text in ALL CAPS (but not too long)
        if text.isupper() and 2 <= len(text) <= 50:
            return True
        
        # Text ending with colon (often indicates a heading)
        if text.endswith(':') and len(text) <= 100:
            return True
        
        # Text with specific formatting patterns
        if re.match(r'^[A-Z][a-z]+ [A-Z][a-z]+', text):  # Title Case Pattern
            return True
        
        return False

    def _chunk_plain_text(self, text: str, document_id: str = "") -> List[ProcessedChunk]:
        """Chunk plain text into ProcessedChunk objects"""
        logger.info(f"Starting plain text chunking (document: {document_id})")
        
        if not text.strip():
            logger.warning("Empty text provided for chunking")
            return []
        
        splitter = TextSplitter(capacity=self.chunk_size, overlap=self.chunk_overlap)
        text_chunks = list(splitter.chunks(text))
        
        processed_chunks = []
        for i, chunk_text in enumerate(text_chunks):
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue
                
            metadata = ChunkMetadata(
                section="Document Content",
                sub_section=None,
                page=1,
                document_id=document_id,
                chunk_index=i
            )
            
            processed_chunk = ProcessedChunk(
                text=chunk_text,
                metadata=metadata
            )
            
            processed_chunks.append(processed_chunk)
        
        logger.info(f"Created {len(processed_chunks)} ProcessedChunk objects from plain text (document: {document_id})")
        return processed_chunks
