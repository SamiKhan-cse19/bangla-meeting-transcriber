"""
Pytest configuration and shared fixtures.
"""
import pytest
import os
import tempfile
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_audio_path():
    """Path to a sample audio file (if it exists)."""
    # This would point to a real sample file in production
    return "tests/fixtures/sample_audio.wav"


@pytest.fixture
def mock_config():
    """Standard mock configuration for tests."""
    return {
        "diarization": {
            "model_name": "pyannote/speaker-diarization-3.1",
            "device": "cpu",
            "use_cache": True
        },
        "segmentation": {
            "min_segment_duration": 1.0,
            "max_segment_duration": 30.0,
            "merge_gap_threshold": 0.5,
            "output_dir": "test_segments"
        },
        "transcription": {
            "whisper_model": "tiny",
            "whisper_implementation": "faster",
            "device": "cpu",
            "quality_threshold": 0.6,
            "use_cache": True
        },
        "speaker_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "meeting_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "quality_control": {
            "min_transcript_length": 10,
            "min_summary_length": 50,
            "max_speaker_imbalance_ratio": 10.0,
            "empty_transcript_threshold": 0.3
        }
    }


@pytest.fixture
def sample_diarization_output():
    """Sample diarization output."""
    return [
        {
            "speaker": "SPEAKER_00",
            "start": 0.0,
            "end": 5.5,
            "duration": 5.5
        },
        {
            "speaker": "SPEAKER_01",
            "start": 6.0,
            "end": 12.3,
            "duration": 6.3
        },
        {
            "speaker": "SPEAKER_00",
            "start": 12.8,
            "end": 18.2,
            "duration": 5.4
        }
    ]


@pytest.fixture
def sample_transcript_segments():
    """Sample transcript segments."""
    from graph.state import TranscriptSegment
    
    return [
        TranscriptSegment(
            speaker="Speaker_1",
            start=0.0,
            end=5.5,
            text="Hello everyone, let's begin the meeting.",
            confidence=0.95,
            model_used="whisper"
        ),
        TranscriptSegment(
            speaker="Speaker_2",
            start=6.0,
            end=12.3,
            text="Thanks for joining. I have an update on the project.",
            confidence=0.92,
            model_used="whisper"
        ),
        TranscriptSegment(
            speaker="Speaker_1",
            start=12.8,
            end=18.2,
            text="Great, please go ahead with your update.",
            confidence=0.94,
            model_used="whisper"
        )
    ]


@pytest.fixture
def sample_speaker_summaries():
    """Sample speaker summaries."""
    from graph.state import SpeakerSummary
    
    return [
        SpeakerSummary(
            speaker="Speaker_1",
            utterance_count=5,
            total_duration=45.2,
            summary="Speaker_1 chaired the meeting and asked clarifying questions.",
            action_items=["Review the proposal by Friday"],
            key_points=["Emphasized timeline importance", "Requested budget update"]
        ),
        SpeakerSummary(
            speaker="Speaker_2",
            utterance_count=8,
            total_duration=67.8,
            summary="Speaker_2 provided project updates and discussed technical challenges.",
            action_items=["Complete API integration", "Schedule follow-up meeting"],
            key_points=["API delays affecting timeline", "Need additional resources"]
        )
    ]


@pytest.fixture(autouse=True)
def setup_test_env(monkeypatch):
    """Set up test environment variables."""
    monkeypatch.setenv("HF_AUTH_TOKEN", "test_token")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")


@pytest.fixture
def mock_ollama_client():
    """Mock Ollama client for testing."""
    from unittest.mock import MagicMock
    
    mock_client = MagicMock()
    mock_client.generate.return_value = "Mock generated text"
    mock_client.summarize_speaker.return_value = {
        "summary": "Mock speaker summary",
        "key_points": ["Point 1", "Point 2"],
        "action_items": ["Action 1"],
        "questions_raised": []
    }
    mock_client.summarize_meeting.return_value = {
        "executive_summary": "Mock meeting summary",
        "key_decisions": ["Decision 1"],
        "action_items": ["Action 1"],
        "open_questions": [],
        "next_steps": ["Step 1"]
    }
    
    return mock_client


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "requires_gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "requires_ollama: marks tests that require Ollama"
    )
