"""
Text processing utilities.
"""
import re
from typing import List, Dict


def clean_transcript_text(text: str) -> str:
    """
    Clean and normalize transcript text.
    
    Args:
        text: Raw transcript text
        
    Returns:
        Cleaned text
    """
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    # Remove common filler words (optional)
    # text = re.sub(r'\b(um|uh|er|ah)\b', '', text, flags=re.IGNORECASE)
    
    return text


def extract_action_items(text: str) -> List[str]:
    """
    Extract action items from text using simple pattern matching.
    
    Args:
        text: Text to analyze
        
    Returns:
        List of potential action items
    """
    action_items = []
    
    # Common action item patterns
    patterns = [
        r'(?:will|should|need to|must|going to)\s+(.+?)(?:\.|$)',
        r'action item[:\s]+(.+?)(?:\.|$)',
        r'todo[:\s]+(.+?)(?:\.|$)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        action_items.extend(matches)
    
    return [item.strip() for item in action_items if item.strip()]


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
    
    Args:
        text: Text to split
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]


def calculate_word_count(text: str) -> int:
    """
    Calculate word count in text.
    
    Args:
        text: Text to count
        
    Returns:
        Number of words
    """
    words = text.split()
    return len(words)


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """
    Extract top keywords from text (simple frequency-based).
    
    Args:
        text: Text to analyze
        top_n: Number of top keywords to return
        
    Returns:
        List of keywords
    """
    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this',
        'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
    }
    
    # Tokenize and count
    words = re.findall(r'\b\w+\b', text.lower())
    word_freq = {}
    
    for word in words:
        if word not in stop_words and len(word) > 3:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    
    return [word for word, freq in sorted_words[:top_n]]


def format_timestamp(seconds: float) -> str:
    """
    Format seconds as HH:MM:SS or MM:SS.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def merge_overlapping_segments(segments: List[Dict]) -> List[Dict]:
    """
    Merge overlapping text segments.
    
    Args:
        segments: List of segments with 'start' and 'end' times
        
    Returns:
        List of merged segments
    """
    if not segments:
        return []
    
    # Sort by start time
    sorted_segments = sorted(segments, key=lambda x: x['start'])
    
    merged = [sorted_segments[0].copy()]
    
    for current in sorted_segments[1:]:
        last_merged = merged[-1]
        
        # Check for overlap
        if current['start'] <= last_merged['end']:
            # Merge
            last_merged['end'] = max(last_merged['end'], current['end'])
            if 'text' in current and 'text' in last_merged:
                last_merged['text'] += ' ' + current['text']
        else:
            # No overlap, add as new segment
            merged.append(current.copy())
    
    return merged


def summarize_text_simple(text: str, max_length: int = 200) -> str:
    """
    Create a simple extractive summary by taking first sentences.
    
    Args:
        text: Text to summarize
        max_length: Maximum length of summary
        
    Returns:
        Summary text
    """
    sentences = split_into_sentences(text)
    
    summary = ""
    for sentence in sentences:
        if len(summary) + len(sentence) <= max_length:
            summary += sentence + ". "
        else:
            break
    
    return summary.strip()
