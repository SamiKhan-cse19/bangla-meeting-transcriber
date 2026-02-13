"""
State management for the meeting transcriber workflow.
This state object is passed between all agents in the LangGraph.
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class DiarizationSegment:
    """Represents a single speaker segment from diarization."""
    speaker: str
    start: float
    end: float
    duration: float = 0.0
    
    def __post_init__(self):
        if self.duration == 0.0:
            self.duration = self.end - self.start


@dataclass
class TranscriptSegment:
    """Represents a transcribed segment with speaker info."""
    speaker: str
    start: float
    end: float
    text: str
    confidence: Optional[float] = None
    model_used: Optional[str] = None


@dataclass
class SpeakerSummary:
    """Summary of a single speaker's contributions."""
    speaker: str
    utterance_count: int
    total_duration: float
    summary: str
    action_items: List[str] = field(default_factory=list)
    key_points: List[str] = field(default_factory=list)


@dataclass
class MeetingState:
    """
    Central state object for the entire meeting transcription workflow.
    Passed through all LangGraph nodes.
    """
    # Input
    audio_path: str
    meeting_id: Optional[str] = None
    
    # Diarization outputs
    diarization: Optional[List[DiarizationSegment]] = None
    raw_diarization: Optional[List[Dict]] = None  # Cache for retry
    
    # Segmentation outputs
    segments: Optional[List[Dict]] = None
    segment_audio_paths: Optional[List[str]] = None
    
    # Transcription outputs
    transcripts: Optional[List[TranscriptSegment]] = None
    transcripts_by_speaker: Optional[Dict[str, List[TranscriptSegment]]] = None
    
    # Summary outputs
    speaker_summaries: Optional[List[SpeakerSummary]] = None
    meeting_summary: Optional[str] = None
    executive_summary: Optional[str] = None
    decisions: Optional[List[str]] = None
    action_items: Optional[List[str]] = None
    open_questions: Optional[List[str]] = None
    
    # Quality Control
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_started_at: Optional[datetime] = None
    processing_completed_at: Optional[datetime] = None
    
    # Cache paths (for efficient retries)
    cache_dir: Optional[str] = None
    diarization_cache_path: Optional[str] = None
    transcription_cache_path: Optional[str] = None
    
    def __post_init__(self):
        """Initialize metadata and timestamps."""
        if self.processing_started_at is None:
            self.processing_started_at = datetime.now()
        
        if self.meeting_id is None:
            self.meeting_id = f"meeting_{self.processing_started_at.strftime('%Y%m%d_%H%M%S')}"
        
        # Initialize default metadata
        if not self.metadata:
            self.metadata = {
                "audio_quality": None,
                "total_speakers": 0,
                "total_duration": 0.0,
                "models_used": {
                    "diarization": None,
                    "transcription": [],
                    "summarization": None
                }
            }
    
    def add_error(self, error: str):
        """Add an error to the state."""
        self.errors.append(f"[{datetime.now().isoformat()}] {error}")
    
    def add_warning(self, warning: str):
        """Add a warning to the state."""
        self.warnings.append(f"[{datetime.now().isoformat()}] {warning}")
    
    def should_retry(self) -> bool:
        """Check if we should retry based on retry count."""
        return self.retry_count < self.max_retries
    
    def mark_complete(self):
        """Mark processing as complete."""
        self.processing_completed_at = datetime.now()
    
    def get_processing_duration(self) -> float:
        """Get total processing duration in seconds."""
        if self.processing_completed_at:
            return (self.processing_completed_at - self.processing_started_at).total_seconds()
        return (datetime.now() - self.processing_started_at).total_seconds()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "meeting_id": self.meeting_id,
            "audio_path": self.audio_path,
            "metadata": self.metadata,
            "errors": self.errors,
            "warnings": self.warnings,
            "processing_duration": self.get_processing_duration(),
            "speaker_count": len(self.speaker_summaries) if self.speaker_summaries else 0,
            "transcript_segments": len(self.transcripts) if self.transcripts else 0
        }
