"""
Time and duration utilities.
"""
from datetime import datetime, timedelta
from typing import Tuple


def seconds_to_hms(seconds: float) -> Tuple[int, int, int]:
    """
    Convert seconds to hours, minutes, seconds.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Tuple of (hours, minutes, seconds)
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    return hours, minutes, secs


def hms_to_seconds(hours: int, minutes: int, seconds: int) -> float:
    """
    Convert hours, minutes, seconds to total seconds.
    
    Args:
        hours: Hours
        minutes: Minutes
        seconds: Seconds
        
    Returns:
        Total seconds
    """
    return hours * 3600 + minutes * 60 + seconds


def format_duration(seconds: float, include_hours: bool = True) -> str:
    """
    Format duration in human-readable form.
    
    Args:
        seconds: Duration in seconds
        include_hours: Whether to include hours even if zero
        
    Returns:
        Formatted string like "1h 23m 45s" or "23m 45s"
    """
    hours, minutes, secs = seconds_to_hms(seconds)
    
    parts = []
    if hours > 0 or include_hours:
        parts.append(f"{hours}h")
    if minutes > 0 or (hours > 0 and secs > 0):
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    
    return " ".join(parts)


def parse_timestamp(timestamp_str: str) -> float:
    """
    Parse timestamp string to seconds.
    Supports formats: "HH:MM:SS", "MM:SS", "SS"
    
    Args:
        timestamp_str: Timestamp string
        
    Returns:
        Time in seconds
    """
    parts = timestamp_str.strip().split(':')
    
    if len(parts) == 3:
        # HH:MM:SS
        hours, minutes, seconds = map(int, parts)
        return hms_to_seconds(hours, minutes, seconds)
    elif len(parts) == 2:
        # MM:SS
        minutes, seconds = map(int, parts)
        return hms_to_seconds(0, minutes, seconds)
    elif len(parts) == 1:
        # SS
        return float(parts[0])
    else:
        raise ValueError(f"Invalid timestamp format: {timestamp_str}")


def get_time_range_label(start: float, end: float) -> str:
    """
    Get a label for a time range.
    
    Args:
        start: Start time in seconds
        end: End time in seconds
        
    Returns:
        Label like "[00:12 - 00:45]"
    """
    start_h, start_m, start_s = seconds_to_hms(start)
    end_h, end_m, end_s = seconds_to_hms(end)
    
    if start_h > 0 or end_h > 0:
        start_str = f"{start_h:02d}:{start_m:02d}:{start_s:02d}"
        end_str = f"{end_h:02d}:{end_m:02d}:{end_s:02d}"
    else:
        start_str = f"{start_m:02d}:{start_s:02d}"
        end_str = f"{end_m:02d}:{end_s:02d}"
    
    return f"[{start_str} - {end_str}]"


def calculate_overlap(start1: float, end1: float, start2: float, end2: float) -> float:
    """
    Calculate overlap between two time ranges.
    
    Args:
        start1: Start of first range
        end1: End of first range
        start2: Start of second range
        end2: End of second range
        
    Returns:
        Overlap duration in seconds (0 if no overlap)
    """
    overlap_start = max(start1, start2)
    overlap_end = min(end1, end2)
    
    if overlap_end > overlap_start:
        return overlap_end - overlap_start
    else:
        return 0.0


def get_datetime_filename() -> str:
    """
    Get current datetime formatted for filenames.
    
    Returns:
        String like "20240204_143022"
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def estimate_reading_time(word_count: int, words_per_minute: int = 200) -> float:
    """
    Estimate reading time in minutes.
    
    Args:
        word_count: Number of words
        words_per_minute: Reading speed
        
    Returns:
        Estimated reading time in minutes
    """
    return word_count / words_per_minute


def create_time_buckets(duration: float, bucket_size: float = 60.0) -> list:
    """
    Create time buckets for analysis.
    
    Args:
        duration: Total duration in seconds
        bucket_size: Size of each bucket in seconds
        
    Returns:
        List of (start, end) tuples for each bucket
    """
    buckets = []
    current = 0.0
    
    while current < duration:
        end = min(current + bucket_size, duration)
        buckets.append((current, end))
        current = end
    
    return buckets
