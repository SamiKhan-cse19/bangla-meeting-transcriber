"""
Tests for the transcription agent.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from graph.state import MeetingState, TranscriptSegment
from agents.transcription_agent import TranscriptionAgent


@pytest.fixture
def mock_state():
    """Create a mock meeting state with segments."""
    state = MeetingState(
        audio_path="test_audio.wav",
        cache_dir="test_cache"
    )
    
    # Add mock segments
    state.segments = [
        {
            "speaker": "Speaker_1",
            "start": 0.0,
            "end": 5.0,
            "duration": 5.0
        },
        {
            "speaker": "Speaker_2",
            "start": 5.5,
            "end": 10.0,
            "duration": 4.5
        }
    ]
    
    # Add mock segment audio paths
    state.segment_audio_paths = [
        "test_segment_1.wav",
        "test_segment_2.wav"
    ]
    
    return state


@pytest.fixture
def mock_whisper():
    """Create a mock Whisper wrapper."""
    with patch('agents.transcription_agent.WhisperWrapper') as mock:
        instance = MagicMock()
        instance.transcribe.return_value = {
            "text": "This is a test transcription.",
            "segments": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "text": "This is a test transcription.",
                    "confidence": 0.95
                }
            ]
        }
        mock.return_value = instance
        yield mock


def test_transcription_agent_initialization():
    """Test that the transcription agent initializes correctly."""
    with patch('agents.transcription_agent.WhisperWrapper'):
        agent = TranscriptionAgent(
            whisper_model="tiny",
            device="cpu"
        )
        
        assert agent is not None
        assert agent.quality_threshold == 0.6


def test_transcription_agent_run_success(mock_state, mock_whisper):
    """Test successful transcription."""
    agent = TranscriptionAgent(whisper_model="tiny", use_cache=False)
    
    result_state = agent.run(mock_state)
    
    assert result_state.transcripts is not None
    assert len(result_state.transcripts) == 2
    assert result_state.transcripts_by_speaker is not None


def test_transcription_agent_cache_loading(mock_state):
    """Test that agent uses cache when available."""
    with patch('agents.transcription_agent.WhisperWrapper'):
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', create=True):
                with patch('pickle.load') as mock_pickle:
                    mock_pickle.return_value = [
                        {
                            "speaker": "Speaker_1",
                            "start": 0.0,
                            "end": 5.0,
                            "text": "Cached text",
                            "confidence": 0.9,
                            "model_used": "whisper"
                        }
                    ]
                    
                    agent = TranscriptionAgent(use_cache=True)
                    result_state = agent.run(mock_state)
                    
                    assert result_state.transcripts is not None
                    assert len(result_state.transcripts) == 1


def test_transcription_agent_handles_errors(mock_state):
    """Test error handling during transcription."""
    with patch('agents.transcription_agent.WhisperWrapper') as mock:
        instance = MagicMock()
        instance.transcribe.side_effect = Exception("Transcription failed")
        mock.return_value = instance
        
        agent = TranscriptionAgent(use_cache=False)
        result_state = agent.run(mock_state)
        
        # Should add failed transcripts
        assert any("[TRANSCRIPTION FAILED]" in t.text for t in result_state.transcripts)
        assert len(result_state.warnings) > 0


def test_organize_by_speaker(mock_state, mock_whisper):
    """Test organization of transcripts by speaker."""
    agent = TranscriptionAgent(whisper_model="tiny", use_cache=False)
    
    result_state = agent.run(mock_state)
    
    assert "Speaker_1" in result_state.transcripts_by_speaker
    assert "Speaker_2" in result_state.transcripts_by_speaker
    assert len(result_state.transcripts_by_speaker["Speaker_1"]) > 0


def test_model_selection():
    """Test model selection logic."""
    with patch('agents.transcription_agent.WhisperWrapper'):
        agent = TranscriptionAgent(quality_threshold=0.6)
        
        # Low quality should use Whisper
        assert agent._should_use_whisper(0.4) == True
        
        # High quality should also use Whisper (for now)
        assert agent._should_use_whisper(0.8) == True
        
        # None should default to Whisper
        assert agent._should_use_whisper(None) == True


def test_confidence_extraction():
    """Test confidence score extraction."""
    with patch('agents.transcription_agent.WhisperWrapper'):
        agent = TranscriptionAgent()
        
        result = {
            "segments": [
                {"confidence": 0.9},
                {"confidence": 0.8}
            ]
        }
        
        confidence = agent._extract_confidence(result)
        assert confidence == 0.85


def test_transcription_without_segments():
    """Test transcription fails gracefully without segments."""
    with patch('agents.transcription_agent.WhisperWrapper'):
        agent = TranscriptionAgent()
        
        state = MeetingState(audio_path="test.wav")
        state.segments = None
        
        result_state = agent.run(state)
        
        assert len(result_state.errors) > 0
        assert "No segments found" in result_state.errors[0]
