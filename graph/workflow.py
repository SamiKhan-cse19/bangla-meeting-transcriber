"""
LangGraph Workflow - Orchestrates the meeting transcription pipeline.
Defines the graph structure with nodes, edges, and conditional routing.
"""
import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, END
from graph.state import MeetingState
from agents.diarization_agent import DiarizationAgent
from agents.segmentation_agent import SegmentationAgent
from agents.transcription_agent import TranscriptionAgent
from agents.speaker_summary_agent import SpeakerSummaryAgent
from agents.meeting_summary_agent import MeetingSummaryAgent
from agents.quality_control_agent import QualityControlAgent

logger = logging.getLogger(__name__)


class MeetingTranscriptionWorkflow:
    """Manages the complete meeting transcription workflow using LangGraph."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the workflow with configuration.
        
        Args:
            config: Configuration dictionary with agent settings
        """
        self.config = config
        
        # Initialize agents
        logger.info("Initializing agents...")
        
        self.diarization_agent = DiarizationAgent(
            **config.get("diarization", {})
        )
        
        self.segmentation_agent = SegmentationAgent(
            **config.get("segmentation", {})
        )
        
        self.transcription_agent = TranscriptionAgent(
            **config.get("transcription", {})
        )
        
        self.speaker_summary_agent = SpeakerSummaryAgent(
            **config.get("speaker_summary", {})
        )
        
        self.meeting_summary_agent = MeetingSummaryAgent(
            **config.get("meeting_summary", {})
        )
        
        self.quality_control_agent = QualityControlAgent(
            **config.get("quality_control", {})
        )
        
        # Build the graph
        self.workflow = self._build_graph()
        
        logger.info("Workflow initialized successfully")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow.
        
        Returns:
            Compiled StateGraph
        """
        logger.info("Building LangGraph workflow...")
        
        # Create the graph
        graph = StateGraph(MeetingState)
        
        # Add nodes (agents)
        graph.add_node("diarize", self.diarization_agent.run)
        graph.add_node("segment", self.segmentation_agent.run)
        graph.add_node("transcribe", self.transcription_agent.run)
        graph.add_node("speaker_summary", self.speaker_summary_agent.run)
        graph.add_node("meeting_summary", self.meeting_summary_agent.run)
        graph.add_node("quality_control", self.quality_control_agent.run)
        
        # Set entry point
        graph.set_entry_point("diarize")
        
        # Add edges (sequential flow)
        graph.add_edge("diarize", "segment")
        graph.add_edge("segment", "transcribe")
        graph.add_edge("transcribe", "speaker_summary")
        graph.add_edge("speaker_summary", "quality_control")
        
        # Add conditional edge from QC
        graph.add_conditional_edges(
            "quality_control",
            self._should_retry,
            {
                "retry": "transcribe",  # Retry transcription if issues found
                "continue": "meeting_summary",  # Continue to final summary
                "fail": END  # End if max retries exceeded
            }
        )
        
        # Final edge
        graph.add_edge("meeting_summary", END)
        
        # Compile the graph
        workflow = graph.compile()
        
        logger.info("LangGraph workflow built successfully")
        return workflow
    
    def _should_retry(self, state: MeetingState) -> str:
        """
        Conditional routing function for quality control.
        
        Args:
            state: Current meeting state
            
        Returns:
            Routing decision: 'retry', 'continue', or 'fail'
        """
        qc_report = state.metadata.get("qc_report", {})
        status = qc_report.get("status", "PASSED")
        
        if status == "RETRY":
            logger.info("QC suggests retry")
            return "retry"
        elif status == "FAILED":
            logger.error("QC failed, max retries exceeded")
            return "fail"
        else:
            logger.info("QC passed, continuing")
            return "continue"
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Execute the workflow.
        
        Args:
            state: Initial meeting state
            
        Returns:
            Final meeting state
        """
        logger.info(f"Starting workflow for {state.audio_path}")
        
        try:
            # Run the workflow
            final_state = self.workflow.invoke(state)
            
            logger.info("Workflow completed successfully")
            logger.info(f"Processing time: {final_state.get_processing_duration():.2f}s")
            
            if final_state.errors:
                logger.warning(f"Completed with {len(final_state.errors)} errors")
            
            if final_state.warnings:
                logger.info(f"Completed with {len(final_state.warnings)} warnings")
            
            return final_state
            
        except Exception as e:
            logger.error(f"Workflow failed: {e}")
            state.add_error(f"Workflow execution failed: {str(e)}")
            return state
    
    def visualize(self, output_path: str = "workflow_graph.png"):
        """
        Visualize the workflow graph.
        
        Args:
            output_path: Path to save the visualization
        """
        try:
            from IPython.display import Image
            
            # Get the graph visualization
            graph_image = self.workflow.get_graph().draw_png()
            
            # Save to file
            with open(output_path, "wb") as f:
                f.write(graph_image)
            
            logger.info(f"Workflow visualization saved to {output_path}")
            
        except Exception as e:
            logger.warning(f"Could not generate visualization: {e}")


def create_workflow(config: Dict[str, Any]) -> MeetingTranscriptionWorkflow:
    """
    Factory function to create a workflow instance.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MeetingTranscriptionWorkflow instance
    """
    return MeetingTranscriptionWorkflow(config)
