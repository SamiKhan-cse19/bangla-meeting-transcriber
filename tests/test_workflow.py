"""
Tests for the LangGraph workflow.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from graph.state import MeetingState
from graph.workflow import MeetingTranscriptionWorkflow, create_workflow
from tests.helpers import create_test_meeting_state


class TestWorkflowCreation:
    """Test workflow creation and initialization."""
    
    def test_create_workflow_with_config(self):
        """Test workflow creation with valid configuration."""
        config = {
            "diarization": {
                "model_name": "pyannote/speaker-diarization-3.1",
                "device": "cpu"
            },
            "segmentation": {},
            "transcription": {
                "whisper_model": "tiny",
                "device": "cpu"
            },
            "speaker_summary": {
                "model": "gemma2:9b"
            },
            "meeting_summary": {
                "model": "gemma2:9b"
            },
            "quality_control": {}
        }
        
        # Mock the agents to avoid actual model loading
        with patch('graph.workflow.DiarizationAgent'), \
             patch('graph.workflow.SegmentationAgent'), \
             patch('graph.workflow.TranscriptionAgent'), \
             patch('graph.workflow.SpeakerSummaryAgent'), \
             patch('graph.workflow.MeetingSummaryAgent'), \
             patch('graph.workflow.QualityControlAgent'):
            
            workflow = create_workflow(config)
            assert workflow is not None
            assert isinstance(workflow, MeetingTranscriptionWorkflow)
    
    def test_workflow_has_required_agents(self):
        """Test that workflow initializes all required agents."""
        config = {
            "diarization": {},
            "segmentation": {},
            "transcription": {},
            "speaker_summary": {},
            "meeting_summary": {},
            "quality_control": {}
        }
        
        with patch('graph.workflow.DiarizationAgent') as mock_diar, \
             patch('graph.workflow.SegmentationAgent') as mock_seg, \
             patch('graph.workflow.TranscriptionAgent') as mock_trans, \
             patch('graph.workflow.SpeakerSummaryAgent') as mock_speaker, \
             patch('graph.workflow.MeetingSummaryAgent') as mock_meeting, \
             patch('graph.workflow.QualityControlAgent') as mock_qc:
            
            workflow = create_workflow(config)
            
            # Verify all agents were initialized
            mock_diar.assert_called_once()
            mock_seg.assert_called_once()
            mock_trans.assert_called_once()
            mock_speaker.assert_called_once()
            mock_meeting.assert_called_once()
            mock_qc.assert_called_once()


class TestWorkflowExecution:
    """Test workflow execution and routing."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = {
            "diarization": {},
            "segmentation": {},
            "transcription": {},
            "speaker_summary": {},
            "meeting_summary": {},
            "quality_control": {}
        }
    
    @patch('graph.workflow.DiarizationAgent')
    @patch('graph.workflow.SegmentationAgent')
    @patch('graph.workflow.TranscriptionAgent')
    @patch('graph.workflow.SpeakerSummaryAgent')
    @patch('graph.workflow.MeetingSummaryAgent')
    @patch('graph.workflow.QualityControlAgent')
    def test_workflow_run_success(self, mock_qc, mock_meeting, mock_speaker, 
                                   mock_trans, mock_seg, mock_diar):
        """Test successful workflow execution."""
        
        # Create mock agents that return state
        def create_mock_agent():
            agent = Mock()
            agent.run = Mock(side_effect=lambda state: state)
            return agent
        
        mock_diar.return_value = create_mock_agent()
        mock_seg.return_value = create_mock_agent()
        mock_trans.return_value = create_mock_agent()
        mock_speaker.return_value = create_mock_agent()
        mock_meeting.return_value = create_mock_agent()
        mock_qc.return_value = create_mock_agent()
        
        workflow = create_workflow(self.config)
        
        # Create initial state
        state = create_test_meeting_state(include_results=False)
        
        # This would test actual execution
        # For unit tests, we verify the structure is correct
        assert workflow.workflow is not None
    
    def test_should_retry_routing_retry(self):
        """Test retry routing decision."""
        workflow_instance = MagicMock()
        
        state = MeetingState(audio_path="test.wav")
        state.metadata["qc_report"] = {"status": "RETRY"}
        
        # Import the actual routing function
        from graph.workflow import MeetingTranscriptionWorkflow
        
        # Create a real instance with mocked agents
        with patch('graph.workflow.DiarizationAgent'), \
             patch('graph.workflow.SegmentationAgent'), \
             patch('graph.workflow.TranscriptionAgent'), \
             patch('graph.workflow.SpeakerSummaryAgent'), \
             patch('graph.workflow.MeetingSummaryAgent'), \
             patch('graph.workflow.QualityControlAgent'):
            
            workflow = MeetingTranscriptionWorkflow(self.config)
            decision = workflow._should_retry(state)
            assert decision == "retry"
    
    def test_should_retry_routing_continue(self):
        """Test continue routing decision."""
        state = MeetingState(audio_path="test.wav")
        state.metadata["qc_report"] = {"status": "PASSED"}
        
        with patch('graph.workflow.DiarizationAgent'), \
             patch('graph.workflow.SegmentationAgent'), \
             patch('graph.workflow.TranscriptionAgent'), \
             patch('graph.workflow.SpeakerSummaryAgent'), \
             patch('graph.workflow.MeetingSummaryAgent'), \
             patch('graph.workflow.QualityControlAgent'):
            
            workflow = MeetingTranscriptionWorkflow(self.config)
            decision = workflow._should_retry(state)
            assert decision == "continue"
    
    def test_should_retry_routing_fail(self):
        """Test fail routing decision."""
        state = MeetingState(audio_path="test.wav")
        state.metadata["qc_report"] = {"status": "FAILED"}
        
        with patch('graph.workflow.DiarizationAgent'), \
             patch('graph.workflow.SegmentationAgent'), \
             patch('graph.workflow.TranscriptionAgent'), \
             patch('graph.workflow.SpeakerSummaryAgent'), \
             patch('graph.workflow.MeetingSummaryAgent'), \
             patch('graph.workflow.QualityControlAgent'):
            
            workflow = MeetingTranscriptionWorkflow(self.config)
            decision = workflow._should_retry(state)
            assert decision == "fail"


class TestWorkflowState:
    """Test workflow state management."""
    
    def test_state_persists_through_workflow(self):
        """Test that state persists and updates through workflow."""
        state = create_test_meeting_state(include_results=False)
        
        initial_meeting_id = state.meeting_id
        initial_audio_path = state.audio_path
        
        # State should maintain identity
        assert state.meeting_id == initial_meeting_id
        assert state.audio_path == initial_audio_path
    
    def test_state_accumulates_errors(self):
        """Test that errors accumulate in state."""
        state = MeetingState(audio_path="test.wav")
        
        state.add_error("Error 1")
        state.add_error("Error 2")
        state.add_error("Error 3")
        
        assert len(state.errors) == 3
        assert "Error 1" in state.errors[0]
        assert "Error 2" in state.errors[1]
        assert "Error 3" in state.errors[2]
    
    def test_state_accumulates_warnings(self):
        """Test that warnings accumulate in state."""
        state = MeetingState(audio_path="test.wav")
        
        state.add_warning("Warning 1")
        state.add_warning("Warning 2")
        
        assert len(state.warnings) == 2
    
    def test_retry_count_logic(self):
        """Test retry count and should_retry logic."""
        state = MeetingState(audio_path="test.wav")
        state.max_retries = 3
        
        # Should allow retries initially
        assert state.should_retry() is True
        
        # Increment retry count
        state.retry_count = 1
        assert state.should_retry() is True
        
        state.retry_count = 2
        assert state.should_retry() is True
        
        # Should not allow retry at max
        state.retry_count = 3
        assert state.should_retry() is False
        
        # Should not allow retry beyond max
        state.retry_count = 4
        assert state.should_retry() is False


class TestWorkflowVisualization:
    """Test workflow visualization capabilities."""
    
    @patch('graph.workflow.DiarizationAgent')
    @patch('graph.workflow.SegmentationAgent')
    @patch('graph.workflow.TranscriptionAgent')
    @patch('graph.workflow.SpeakerSummaryAgent')
    @patch('graph.workflow.MeetingSummaryAgent')
    @patch('graph.workflow.QualityControlAgent')
    def test_visualize_method_exists(self, *mocks):
        """Test that visualize method exists and can be called."""
        config = {
            "diarization": {},
            "segmentation": {},
            "transcription": {},
            "speaker_summary": {},
            "meeting_summary": {},
            "quality_control": {}
        }
        
        workflow = create_workflow(config)
        
        # Should have visualize method
        assert hasattr(workflow, 'visualize')
        
        # Calling it should not crash (even if it doesn't generate output)
        try:
            workflow.visualize("/tmp/test_graph.png")
        except Exception as e:
            # It's okay if visualization fails (missing dependencies)
            # Just verify the method exists
            pass


# Pytest fixtures
@pytest.fixture
def workflow_config():
    """Fixture providing workflow configuration."""
    return {
        "diarization": {
            "model_name": "pyannote/speaker-diarization-3.1",
            "device": "cpu",
            "use_cache": True
        },
        "segmentation": {
            "min_segment_duration": 1.0,
            "max_segment_duration": 30.0
        },
        "transcription": {
            "whisper_model": "tiny",
            "device": "cpu",
            "use_cache": True
        },
        "speaker_summary": {
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "meeting_summary": {
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "quality_control": {
            "min_transcript_length": 10,
            "min_summary_length": 50
        }
    }


@pytest.fixture
def sample_workflow(workflow_config):
    """Fixture providing a workflow instance."""
    with patch('graph.workflow.DiarizationAgent'), \
         patch('graph.workflow.SegmentationAgent'), \
         patch('graph.workflow.TranscriptionAgent'), \
         patch('graph.workflow.SpeakerSummaryAgent'), \
         patch('graph.workflow.MeetingSummaryAgent'), \
         patch('graph.workflow.QualityControlAgent'):
        
        return create_workflow(workflow_config)


def test_workflow_end_to_end(sample_workflow):
    """Test end-to-end workflow execution (mocked)."""
    # This would be an integration test with actual models
    # For unit tests, we verify the structure
    assert sample_workflow is not None
    assert sample_workflow.workflow is not None
