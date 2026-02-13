"""
Meeting Summary Agent - Creates executive summary of the entire meeting.
Uses Gemma 3n via Ollama for local inference.
"""
import logging
from graph.state import MeetingState
from models.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


class MeetingSummaryAgent:
    """Agent responsible for generating overall meeting summary."""
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model: str = "gemma2:9b",
        temperature: float = 0.3
    ):
        """
        Initialize the meeting summary agent.
        
        Args:
            ollama_url: URL for Ollama API
            model: Model name to use
            temperature: Sampling temperature
        """
        self.temperature = temperature
        self.llm = OllamaClient(
            base_url=ollama_url,
            model=model
        )
        
        logger.info(f"Meeting summary agent initialized with {model}")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Generate overall meeting summary.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with meeting summary
        """
        logger.info("Starting meeting summarization")
        
        if not state.speaker_summaries:
            error_msg = "No speaker summaries available"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
        
        try:
            # Prepare speaker summaries for LLM
            summary_dicts = [
                {
                    "speaker": s.speaker,
                    "summary": s.summary,
                    "key_points": s.key_points,
                    "action_items": s.action_items
                }
                for s in state.speaker_summaries
            ]
            
            # Generate meeting summary
            meeting_summary_result = self.llm.summarize_meeting(
                speaker_summaries=summary_dicts,
                meeting_context=state.metadata.get("meeting_context")
            )
            
            # Extract structured information
            state.executive_summary = meeting_summary_result.get("executive_summary", "")
            state.decisions = meeting_summary_result.get("key_decisions", [])
            state.action_items = meeting_summary_result.get("action_items", [])
            state.open_questions = meeting_summary_result.get("open_questions", [])
            
            # Create full meeting summary text
            summary_parts = [
                "# Meeting Summary",
                "",
                "## Executive Summary",
                state.executive_summary,
                ""
            ]
            
            if state.decisions:
                summary_parts.extend([
                    "## Key Decisions",
                    *[f"- {d}" for d in state.decisions],
                    ""
                ])
            
            if state.action_items:
                summary_parts.extend([
                    "## Action Items",
                    *[f"- {a}" for a in state.action_items],
                    ""
                ])
            
            if state.open_questions:
                summary_parts.extend([
                    "## Open Questions",
                    *[f"- {q}" for q in state.open_questions],
                    ""
                ])
            
            # Add speaker contributions
            summary_parts.extend([
                "## Speaker Contributions",
                ""
            ])
            
            for speaker_summary in state.speaker_summaries:
                summary_parts.extend([
                    f"### {speaker_summary.speaker}",
                    speaker_summary.summary,
                    ""
                ])
                
                if speaker_summary.key_points:
                    summary_parts.extend([
                        "**Key Points:**",
                        *[f"- {p}" for p in speaker_summary.key_points],
                        ""
                    ])
            
            state.meeting_summary = "\n".join(summary_parts)
            
            # Mark processing as complete
            state.mark_complete()
            
            logger.info("Meeting summarization complete")
            logger.info(f"Summary length: {len(state.meeting_summary)} characters")
            
            return state
            
        except Exception as e:
            error_msg = f"Meeting summarization failed: {str(e)}"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
