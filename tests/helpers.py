"""
Test helpers and fixtures for unit testing.
"""
import tempfile
from pathlib import Path
from typing import List, Dict
import numpy as np
from graph.state import MeetingState, DiarizationSegment, TranscriptSegment, SpeakerSummary


def create_test_audio_file(duration: float = 10.0, sample_rate: int = 16000) -> str:
    """
    Create a temporary test audio file with simple sine wave.
    
    Args:
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        
    Returns:
        Path to temporary audio file
    """
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("soundfile is required for creating test audio files")
    
    # Generate sine wave
    t = np.linspace(0, duration, int(sample_rate * duration))
    frequency = 440  # A4 note
    audio = np.sin(2 * np.pi * frequency * t) * 0.3
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(temp_file.name, audio, sample_rate)
    
    return temp_file.name


def create_mock_diarization(num_speakers: int = 2, num_segments: int = 10) -> List[DiarizationSegment]:
    """
    Create mock diarization segments for testing.
    
    Args:
        num_speakers: Number of speakers
        num_segments: Number of segments
        
    Returns:
        List of DiarizationSegment objects
    """
    segments = []
    current_time = 0.0
    
    for i in range(num_segments):
        speaker_id = i % num_speakers
        duration = np.random.uniform(2.0, 10.0)
        
        segment = DiarizationSegment(
            speaker=f"SPEAKER_{speaker_id:02d}",
            start=current_time,
            end=current_time + duration,
            duration=duration
        )
        segments.append(segment)
        
        current_time += duration + np.random.uniform(0.5, 2.0)  # Gap
    
    return segments


def create_mock_transcripts(diarization: List[DiarizationSegment]) -> List[TranscriptSegment]:
    """
    Create mock transcripts from diarization segments.
    
    Args:
        diarization: List of diarization segments
        
    Returns:
        List of TranscriptSegment objects
    """
    sample_texts = [
        "We need to discuss the project timeline.",
        "I agree with that approach.",
        "Let's schedule a follow-up meeting.",
        "Can you send me those documents?",
        "I'll work on the presentation.",
        "That sounds like a good plan.",
        "We should prioritize the critical items.",
        "I have some concerns about the budget.",
        "Let me check with the team.",
        "We can finalize this next week."
    ]
    
    transcripts = []
    
    for i, seg in enumerate(diarization):
        text = sample_texts[i % len(sample_texts)]
        
        transcript = TranscriptSegment(
            speaker=seg.speaker,
            start=seg.start,
            end=seg.end,
            text=text,
            confidence=np.random.uniform(0.7, 0.95),
            model_used="whisper"
        )
        transcripts.append(transcript)
    
    return transcripts


def create_mock_speaker_summaries(speakers: List[str]) -> List[SpeakerSummary]:
    """
    Create mock speaker summaries for testing.
    
    Args:
        speakers: List of speaker IDs
        
    Returns:
        List of SpeakerSummary objects
    """
    summaries = []
    
    for speaker in speakers:
        summary = SpeakerSummary(
            speaker=speaker,
            utterance_count=np.random.randint(5, 15),
            total_duration=np.random.uniform(60.0, 300.0),
            summary=f"{speaker} contributed valuable insights on project planning and resource allocation.",
            action_items=[
                f"Will review the proposal by Friday",
                f"Need to coordinate with the design team"
            ],
            key_points=[
                "Emphasized the importance of timeline adherence",
                "Raised concerns about resource constraints"
            ]
        )
        summaries.append(summary)
    
    return summaries


def create_test_meeting_state(
    audio_path: str = "test_audio.wav",
    include_results: bool = True
) -> MeetingState:
    """
    Create a test MeetingState with optional mock data.
    
    Args:
        audio_path: Path to audio file
        include_results: Whether to include mock results
        
    Returns:
        MeetingState object
    """
    state = MeetingState(
        audio_path=audio_path,
        meeting_id="test_meeting_001",
        cache_dir="test_cache"
    )
    
    if include_results:
        # Add mock diarization
        state.diarization = create_mock_diarization(num_speakers=2, num_segments=8)
        
        # Add mock segments
        state.segments = [
            {
                "speaker": seg.speaker,
                "start": seg.start,
                "end": seg.end,
                "duration": seg.duration
            }
            for seg in state.diarization
        ]
        
        # Add mock transcripts
        state.transcripts = create_mock_transcripts(state.diarization)
        
        # Organize by speaker
        state.transcripts_by_speaker = {}
        for transcript in state.transcripts:
            if transcript.speaker not in state.transcripts_by_speaker:
                state.transcripts_by_speaker[transcript.speaker] = []
            state.transcripts_by_speaker[transcript.speaker].append(transcript)
        
        # Add mock speaker summaries
        speakers = list(set(seg.speaker for seg in state.diarization))
        state.speaker_summaries = create_mock_speaker_summaries(speakers)
        
        # Add mock meeting summary
        state.meeting_summary = "# Meeting Summary\n\nThis was a productive meeting..."
        state.executive_summary = "The team discussed project timeline and resource allocation."
        state.decisions = ["Approved the new timeline", "Allocated additional resources"]
        state.action_items = ["Review proposal by Friday", "Schedule follow-up meeting"]
        
        # Update metadata
        state.metadata["total_speakers"] = len(speakers)
        state.metadata["total_duration"] = max(seg.end for seg in state.diarization)
    
    return state


def assert_state_valid(state: MeetingState) -> bool:
    """
    Assert that a MeetingState is valid.
    
    Args:
        state: MeetingState to validate
        
    Returns:
        True if valid
        
    Raises:
        AssertionError if invalid
    """
    assert state.audio_path, "audio_path is required"
    assert state.meeting_id, "meeting_id is required"
    
    if state.diarization:
        assert len(state.diarization) > 0, "diarization should not be empty"
        for seg in state.diarization:
            assert seg.start >= 0, "start time must be non-negative"
            assert seg.end > seg.start, "end time must be after start time"
    
    if state.transcripts:
        assert len(state.transcripts) > 0, "transcripts should not be empty"
        for trans in state.transcripts:
            assert trans.text, "transcript text should not be empty"
    
    if state.speaker_summaries:
        assert len(state.speaker_summaries) > 0, "speaker_summaries should not be empty"
    
    return True


class MockLLMClient:
    """Mock LLM client for testing."""
    
    def __init__(self):
        self.call_count = 0
    
    def summarize_speaker(self, speaker: str, utterances: List[str], context=None) -> Dict:
        """Mock speaker summarization."""
        self.call_count += 1
        
        return {
            "summary": f"Mock summary for {speaker} with {len(utterances)} utterances.",
            "key_points": ["Point 1", "Point 2"],
            "action_items": ["Action 1"],
            "questions_raised": ["Question 1"]
        }
    
    def summarize_meeting(self, speaker_summaries: List[Dict], meeting_context=None) -> Dict:
        """Mock meeting summarization."""
        self.call_count += 1
        
        return {
            "executive_summary": f"Mock meeting summary with {len(speaker_summaries)} speakers.",
            "key_decisions": ["Decision 1", "Decision 2"],
            "action_items": ["Action 1 (Owner)", "Action 2 (Owner)"],
            "open_questions": ["Question 1"],
            "next_steps": ["Step 1", "Step 2"]
        }


class MockWhisperModel:
    """Mock Whisper model for testing."""
    
    def __init__(self):
        self.call_count = 0
    
    def transcribe(self, audio_path: str, **kwargs) -> Dict:
        """Mock transcription."""
        self.call_count += 1
        
        return {
            "text": "This is a mock transcription of the audio file.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "text": "This is a mock transcription",
                    "confidence": 0.9
                },
                {
                    "start": 5.0,
                    "end": 10.0,
                    "text": "of the audio file.",
                    "confidence": 0.85
                }
            ],
            "language": "en",
            "language_probability": 0.95
        }


def cleanup_test_files(*paths: str):
    """
    Clean up test files.
    
    Args:
        *paths: Paths to files to delete
    """
    import os
    
    for path in paths:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except Exception:
            pass
