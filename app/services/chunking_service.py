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

        # Step 1: Analyze first 2-3 pages to learn level 1 heading patterns
        level1_characteristics = self._analyze_level1_patterns(structured_pages[:3], body_font_size)
        logger.info(f"Learned level 1 characteristics: {level1_characteristics}")

        # Patterns for different heading types (fallback patterns)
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
                    
                    # Check if it's a level 1 heading using learned characteristics
                    is_level1_heading = self._matches_level1_characteristics(text, el, level1_characteristics, body_font_size)
                    
                    # Fallback: Check if it's a level 1 heading (any pattern) BUT with strict formatting requirements
                    if not is_level1_heading:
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

    def _analyze_level1_patterns(self, first_pages: List[dict], body_font_size: float) -> dict:
        """Analyze first few pages to learn level 1 heading characteristics"""
        level1_candidates = []
        
        # Fallback patterns to help identify potential level 1 headings
        potential_level1_patterns = [
            re.compile(r"^Section\s+[A-Z]\)\s*.+", re.IGNORECASE),  # Section A) Heading
            re.compile(r"^SECTION\s+[A-Z]\)\s*.+", re.IGNORECASE),  # SECTION A) Heading
            re.compile(r"^[A-Z]\)\s*.+"),                   # A) Heading
            re.compile(r"^SECTION\s+[IVX]+\s*.+", re.IGNORECASE),   # SECTION I, SECTION II
            re.compile(r"^Chapter\s+\d+\s*.+", re.IGNORECASE),      # Chapter 1
            re.compile(r"^Part\s+[IVX]+\s*.+", re.IGNORECASE),      # Part I, Part II
        ]
        
        # Strong level 1 indicators - these keywords suggest major sections
        strong_level1_keywords = [
            'preamble', 'definitions', 'general conditions', 'coverage', 
            'benefits', 'exclusions', 'claims', 'schedule', 'annexure',
            'insuring agreement', 'policy conditions', 'terms and conditions'
        ]
        
        for page in first_pages:
            for el in page.get("elements", []):
                if el["type"] == "text":
                    text = el["text"].strip()
                    text_lower = text.lower()
                    
                    # Skip if it's clearly a numbered definition (like "1. Accident:-")
                    if re.match(r'^\d+\.\s+[A-Z][a-z]+.*:-?$', text):
                        continue
                    
                    # Look for potential level 1 headings based on:
                    # 1. Strong pattern matching (Section A), etc.)
                    # 2. Strong level 1 keywords
                    # 3. Significant formatting differences
                    
                    matches_strong_pattern = any(pattern.match(text) for pattern in potential_level1_patterns)
                    
                    # Check for strong level 1 keywords
                    has_level1_keywords = any(keyword in text_lower for keyword in strong_level1_keywords)
                    
                    # Significant formatting - must be notably different from body text
                    has_strong_formatting = (
                        el["font_size"] > body_font_size + 1.0 or  # Significantly larger
                        (el["is_bold"] and text.isupper() and len(text) > 10) or  # Bold + ALL CAPS + substantial
                        (text.isupper() and len(text) > 15 and any(keyword in text_lower for keyword in ['section', 'chapter', 'part']))  # ALL CAPS section headers
                    )
                    
                    # Must match at least one strong criterion
                    if matches_strong_pattern or has_level1_keywords or has_strong_formatting:
                        level1_candidates.append({
                            'text': text,
                            'font_size': el['font_size'],
                            'is_bold': el['is_bold'],
                            'is_caps': text.isupper(),
                            'length': len(text),
                            'matches_pattern': matches_strong_pattern,
                            'has_keywords': has_level1_keywords,
                            'page': page.get('page', 1)
                        })
        
        if not level1_candidates:
            logger.warning("No level 1 heading candidates found in first pages, using fallback")
            return self._get_fallback_characteristics(body_font_size)
        
        # Filter to keep only the most consistent patterns
        # If we have keyword-based candidates, prefer those
        keyword_candidates = [c for c in level1_candidates if c['has_keywords']]
        if len(keyword_candidates) >= 2:
            level1_candidates = keyword_candidates
            logger.info(f"Focusing on {len(keyword_candidates)} keyword-based level 1 candidates")
        
        # If we have pattern-based candidates (like Section A)), prefer those
        pattern_candidates = [c for c in level1_candidates if c['matches_pattern']]
        if len(pattern_candidates) >= 2:
            level1_candidates = pattern_candidates
            logger.info(f"Focusing on {len(pattern_candidates)} pattern-based level 1 candidates")
        
        # Analyze the characteristics
        characteristics = {
            'font_sizes': [c['font_size'] for c in level1_candidates],
            'bold_ratio': sum(1 for c in level1_candidates if c['is_bold']) / len(level1_candidates),
            'caps_ratio': sum(1 for c in level1_candidates if c['is_caps']) / len(level1_candidates),
            'avg_length': sum(c['length'] for c in level1_candidates) / len(level1_candidates),
            'patterns': [c['text'] for c in level1_candidates],
            'candidates_count': len(level1_candidates)
        }
        
        # Determine thresholds
        if characteristics['font_sizes']:
            characteristics['min_font_size'] = min(characteristics['font_sizes'])
            characteristics['max_font_size'] = max(characteristics['font_sizes'])
            characteristics['avg_font_size'] = sum(characteristics['font_sizes']) / len(characteristics['font_sizes'])
        else:
            characteristics['min_font_size'] = body_font_size + 1
            characteristics['max_font_size'] = body_font_size + 3
            characteristics['avg_font_size'] = body_font_size + 2
            
        logger.info(f"Found {len(level1_candidates)} refined level 1 candidates: {[c['text'][:40] + '...' if len(c['text']) > 40 else c['text'] for c in level1_candidates[:5]]}")
        
        return characteristics

    def _get_fallback_characteristics(self, body_font_size: float) -> dict:
        """Fallback characteristics when no clear patterns are found"""
        return {
            'font_sizes': [body_font_size + 2],
            'bold_ratio': 0.7,
            'caps_ratio': 0.3,
            'avg_length': 20,
            'patterns': [],
            'candidates_count': 0,
            'min_font_size': body_font_size + 1,
            'max_font_size': body_font_size + 4,
            'avg_font_size': body_font_size + 2
        }

    def _matches_level1_characteristics(self, text: str, element: dict, characteristics: dict, body_font_size: float) -> bool:
        """Check if text matches the learned level 1 heading characteristics"""
        
        # If we have very few candidates, be more conservative
        if characteristics['candidates_count'] < 2:
            return False
        
        # Skip numbered definitions that look like "1. Something:-"
        if re.match(r'^\d+\.\s+[A-Z][a-z]+.*:-?$', text):
            return False
            
        font_size = element['font_size']
        is_bold = element['is_bold']
        is_caps = text.isupper()
        text_length = len(text)
        text_lower = text.lower()
        
        # Check if this follows the same structural pattern as learned examples
        pattern_matches = self._check_structural_pattern(text, characteristics['patterns'])
        
        # For documents with strong patterns (like "SECTION A)"), be very strict
        has_section_pattern = any('section' in p.lower() and ')' in p for p in characteristics['patterns'])
        if has_section_pattern:
            # Must match the section pattern exactly
            if not re.match(r'^SECTION\s+[A-Z]\)', text, re.IGNORECASE):
                return False
        
        # Check for level 1 keywords consistency
        level1_keywords = ['preamble', 'definitions', 'general conditions', 'coverage', 
                          'benefits', 'exclusions', 'claims', 'schedule', 'annexure',
                          'insuring agreement', 'policy conditions', 'terms and conditions']
        
        has_level1_keyword = any(keyword in text_lower for keyword in level1_keywords)
        
        # If learned patterns have keywords, prefer keyword-based matching
        pattern_texts = [p.lower() for p in characteristics['patterns']]
        learned_has_keywords = any(any(keyword in pt for keyword in level1_keywords) for pt in pattern_texts)
        
        if learned_has_keywords and not has_level1_keyword and not pattern_matches:
            return False
        
        # Font size matching (more lenient if pattern matches strongly)
        font_tolerance = 1.0 if pattern_matches else 0.5
        font_matches = (
            font_size >= characteristics['min_font_size'] - font_tolerance and
            font_size <= characteristics['max_font_size'] + font_tolerance
        ) or font_size > body_font_size + 1.0  # Or significantly larger than body
        
        # Bold matching - if most level 1s are bold, this should be bold too
        bold_matches = (
            (characteristics['bold_ratio'] > 0.7 and is_bold) or  # Should be bold
            (characteristics['bold_ratio'] < 0.3 and not is_bold) or  # Should not be bold
            (0.3 <= characteristics['bold_ratio'] <= 0.7)  # Mixed - don't enforce strictly
        )
        
        # Caps matching - similar logic for caps
        caps_matches = (
            (characteristics['caps_ratio'] > 0.7 and is_caps) or  # Should be caps
            (characteristics['caps_ratio'] < 0.3 and not is_caps) or  # Should not be caps
            (0.3 <= characteristics['caps_ratio'] <= 0.7)  # Mixed - don't enforce strictly
        )
        
        # Length should be reasonable (not too short, not too long)
        length_reasonable = 5 <= text_length <= 150
        
        # Calculate required criteria based on pattern strength
        if pattern_matches and (has_section_pattern or has_level1_keyword):
            # Strong pattern match - be more lenient on other criteria
            required_criteria = 3
        else:
            # Weak pattern match - require more criteria
            required_criteria = 4
        
        # Must match most criteria
        criteria_met = sum([
            font_matches,
            bold_matches, 
            caps_matches,
            length_reasonable,
            pattern_matches or has_level1_keyword  # Either structural pattern or keyword
        ])
        
        is_match = criteria_met >= required_criteria
        
        if is_match:
            logger.debug(f"Level 1 match: '{text[:40]}...' - Font: {font_matches}, Bold: {bold_matches}, Caps: {caps_matches}, Length: {length_reasonable}, Pattern/Keyword: {pattern_matches or has_level1_keyword}")
        
        return is_match

    def _check_structural_pattern(self, text: str, pattern_examples: List[str]) -> bool:
        """Check if text follows similar structural patterns to known level 1 headings"""
        if not pattern_examples:
            return False  # No patterns to match against
            
        text_lower = text.lower().strip()
        
        # Look for similar structural elements
        for example in pattern_examples:
            example_lower = example.lower().strip()
            
            # Check for similar section patterns (strongest match)
            if 'section' in text_lower and 'section' in example_lower:
                # Both should follow "SECTION X)" pattern
                text_section_match = re.match(r'^section\s+[a-z]\)', text_lower)
                example_section_match = re.match(r'^section\s+[a-z]\)', example_lower)
                if text_section_match and example_section_match:
                    return True
                    
            # Check for similar chapter patterns  
            if 'chapter' in text_lower and 'chapter' in example_lower:
                return True
                
            # Check for similar part patterns
            if 'part' in text_lower and 'part' in example_lower:
                return True
        
        # Check for common level 1 keywords that appear in examples
        example_keywords = set()
        for example in pattern_examples:
            example_lower = example.lower()
            level1_keywords = ['preamble', 'definitions', 'general', 'coverage', 'benefits', 
                              'exclusions', 'claims', 'conditions', 'schedule', 'annexure',
                              'insuring agreement', 'policy conditions', 'terms and conditions']
            
            for keyword in level1_keywords:
                if keyword in example_lower:
                    example_keywords.add(keyword)
        
        # If text contains any of the keywords found in examples, it's a match
        for keyword in example_keywords:
            if keyword in text_lower:
                return True
                
        return False
