"""
LangGraph node functions.
These are wrapper functions that agents use as graph nodes.
"""
from graph.state import MeetingState
from agents.diarization_agent import DiarizationAgent
from agents.segmentation_agent import SegmentationAgent
from agents.transcription_agent import TranscriptionAgent
from agents.speaker_summary_agent import SpeakerSummaryAgent
from agents.meeting_summary_agent import MeetingSummaryAgent
from agents.quality_control_agent import QualityControlAgent
import logging

logger = logging.getLogger(__name__)


class GraphNodes:
    """Container for graph node functions."""
    
    def __init__(
        self,
        diarization_agent: DiarizationAgent,
        segmentation_agent: SegmentationAgent,
        transcription_agent: TranscriptionAgent,
        speaker_summary_agent: SpeakerSummaryAgent,
        meeting_summary_agent: MeetingSummaryAgent,
        quality_control_agent: QualityControlAgent
    ):
        """
        Initialize graph nodes with agent instances.
        
        Args:
            diarization_agent: Diarization agent instance
            segmentation_agent: Segmentation agent instance
            transcription_agent: Transcription agent instance
            speaker_summary_agent: Speaker summary agent instance
            meeting_summary_agent: Meeting summary agent instance
            quality_control_agent: Quality control agent instance
        """
        self.diarization_agent = diarization_agent
        self.segmentation_agent = segmentation_agent
        self.transcription_agent = transcription_agent
        self.speaker_summary_agent = speaker_summary_agent
        self.meeting_summary_agent = meeting_summary_agent
        self.quality_control_agent = quality_control_agent
    
    def diarize(self, state: MeetingState) -> MeetingState:
        """
        Diarization node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Diarization")
        return self.diarization_agent.run(state)
    
    def segment(self, state: MeetingState) -> MeetingState:
        """
        Segmentation node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Segmentation")
        return self.segmentation_agent.run(state)
    
    def transcribe(self, state: MeetingState) -> MeetingState:
        """
        Transcription node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Transcription")
        return self.transcription_agent.run(state)
    
    def speaker_summary(self, state: MeetingState) -> MeetingState:
        """
        Speaker summary node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Speaker Summary")
        return self.speaker_summary_agent.run(state)
    
    def meeting_summary(self, state: MeetingState) -> MeetingState:
        """
        Meeting summary node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Meeting Summary")
        return self.meeting_summary_agent.run(state)
    
    def quality_control(self, state: MeetingState) -> MeetingState:
        """
        Quality control node.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state
        """
        logger.info("Node: Quality Control")
        return self.quality_control_agent.run(state)
