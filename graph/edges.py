"""
LangGraph edge functions for conditional routing.
"""
from graph.state import MeetingState
import logging

logger = logging.getLogger(__name__)


def should_retry_transcription(state: MeetingState) -> str:
    """
    Determine if transcription should be retried based on QC results.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'retry', 'continue', or 'fail'
    """
    qc_report = state.metadata.get("qc_report", {})
    status = qc_report.get("status", "PASSED")
    
    if status == "RETRY":
        logger.info("QC Edge: Routing to retry")
        return "retry"
    elif status == "FAILED":
        logger.error("QC Edge: Max retries exceeded, routing to fail")
        return "fail"
    else:
        logger.info("QC Edge: Routing to continue")
        return "continue"


def check_diarization_success(state: MeetingState) -> str:
    """
    Check if diarization was successful.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'success' or 'fail'
    """
    if state.diarization and len(state.diarization) > 0:
        logger.info("Diarization Edge: Success")
        return "success"
    else:
        logger.error("Diarization Edge: Failed")
        return "fail"


def check_transcription_quality(state: MeetingState) -> str:
    """
    Check transcription quality and route accordingly.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'good', 'poor', or 'fail'
    """
    if not state.transcripts:
        return "fail"
    
    # Calculate success rate
    valid_count = sum(
        1 for t in state.transcripts
        if t.text and t.text != "[TRANSCRIPTION FAILED]" and len(t.text) > 10
    )
    
    success_rate = valid_count / len(state.transcripts)
    
    if success_rate >= 0.8:
        logger.info(f"Transcription Edge: Good quality ({success_rate:.1%})")
        return "good"
    elif success_rate >= 0.5:
        logger.warning(f"Transcription Edge: Poor quality ({success_rate:.1%})")
        return "poor"
    else:
        logger.error(f"Transcription Edge: Failed ({success_rate:.1%})")
        return "fail"


def check_speaker_count(state: MeetingState) -> str:
    """
    Route based on number of speakers detected.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'single', 'multiple', or 'unknown'
    """
    speaker_count = state.metadata.get("total_speakers", 0)
    
    if speaker_count == 1:
        logger.info("Speaker Count Edge: Single speaker")
        return "single"
    elif speaker_count > 1:
        logger.info(f"Speaker Count Edge: Multiple speakers ({speaker_count})")
        return "multiple"
    else:
        logger.warning("Speaker Count Edge: Unknown speaker count")
        return "unknown"


def should_use_fallback_model(state: MeetingState) -> str:
    """
    Determine if fallback transcription model should be used.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'primary' or 'fallback'
    """
    audio_quality = state.metadata.get("audio_quality", 0.5)
    
    if audio_quality < 0.5:
        logger.info("Model Selection Edge: Using fallback model (low quality)")
        return "fallback"
    else:
        logger.info("Model Selection Edge: Using primary model")
        return "primary"


def route_by_duration(state: MeetingState, short_threshold: float = 300.0) -> str:
    """
    Route based on meeting duration.
    
    Args:
        state: Current meeting state
        short_threshold: Threshold in seconds for short meetings
        
    Returns:
        Routing decision: 'short' or 'long'
    """
    duration = state.metadata.get("total_duration", 0.0)
    
    if duration < short_threshold:
        logger.info(f"Duration Edge: Short meeting ({duration:.1f}s)")
        return "short"
    else:
        logger.info(f"Duration Edge: Long meeting ({duration:.1f}s)")
        return "long"


def check_errors(state: MeetingState) -> str:
    """
    Check if there are critical errors.
    
    Args:
        state: Current meeting state
        
    Returns:
        Routing decision: 'has_errors' or 'no_errors'
    """
    if state.errors:
        logger.warning(f"Error Check Edge: Found {len(state.errors)} errors")
        return "has_errors"
    else:
        logger.info("Error Check Edge: No errors")
        return "no_errors"
