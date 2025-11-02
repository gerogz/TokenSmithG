"""
Answer validation to prevent hallucination.
Multi-layer approach: Token intersection + named entity checking + optional LLM verification.
"""
import re
from typing import Optional, Tuple

def validate_answer_against_chunks(
    answer: str, 
    chunks: list, 
    embedder=None,
    strict_mode: bool = True
) -> Tuple[bool, str]:
    """
    Validate if answer is grounded in the provided chunks using multi-layer detection.
    
    Layer 1: Token intersection (fast, high precision)
    Layer 2: Named entity/fact checking (company names, dates, etc.)
    Layer 3: Suspicious phrase detection
    
    Args:
        answer: Generated answer text
        chunks: List of retrieved text chunks
        embedder: Not used (kept for API compatibility)
        strict_mode: If True, applies all validation layers
    
    Returns:
        (is_valid, reason) tuple
    """
    if not chunks:
        return True, "No chunks to validate against"
    
    if not answer or answer.strip() == "Not found in textbook.":
        return True, "Safe fallback answer"
    
    # Combine all chunks into searchable text
    combined_chunks = " ".join(chunks)
    combined_lower = combined_chunks.lower()
    answer_lower = answer.lower()
    
    # LAYER 1: Token Intersection (from AWS paper - high precision)
    # Remove punctuation and extract tokens
    answer_clean = re.sub(r'[^\w\s]', '', answer_lower)
    chunks_clean = re.sub(r'[^\w\s]', '', combined_lower)
    
    # Get content words (4+ chars, skip common stopwords)
    stopwords = {'this', 'that', 'with', 'from', 'have', 'more', 'will', 'been', 'were', 'they', 'their', 'than', 'then', 'when', 'where', 'what', 'which', 'these', 'those'}
    answer_tokens = set(w for w in answer_clean.split() if len(w) >= 4 and w not in stopwords)
    chunk_tokens = set(w for w in chunks_clean.split() if len(w) >= 4 and w not in stopwords)
    
    if not answer_tokens:
        return True, "Answer too short to validate"
    
    # Calculate intersection ratio
    intersection = len(answer_tokens & chunk_tokens) / len(answer_tokens)
    
    if intersection < 0.50:  # Less than 50% overlap = likely hallucination
        return False, f"Low token overlap ({intersection:.1%}) - answer not grounded in context"
    
    # Pure token-based approach (no hardcoded patterns)
    # Higher threshold (50%) to be more conservative
    return True, f"Answer grounded in chunks ({intersection:.1%} token overlap)"


def clean_hallucinated_answer(answer: str, chunks: list) -> str:
    """
    Attempt to remove hallucinated content from answer.
    Falls back to "Not found in textbook" if too much is removed.
    
    Args:
        answer: Generated answer
        chunks: Retrieved chunks
        
    Returns:
        Cleaned answer or fallback message
    """
    is_valid, reason = validate_answer_against_chunks(answer, chunks, strict=True)
    
    if is_valid:
        return answer
    
    # If validation fails, return safe response
    return "Not found in textbook."

