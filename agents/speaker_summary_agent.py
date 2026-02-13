"""
Speaker Summary Agent - Summarizes each speaker's contributions using LLM.
Uses Gemma 3n via Ollama for local inference.
"""
import logging
from typing import List
from graph.state import MeetingState, SpeakerSummary
from models.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


class SpeakerSummaryAgent:
    """Agent responsible for summarizing individual speaker contributions."""
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model: str = "gemma2:9b",
        temperature: float = 0.3
    ):
        """
        Initialize the speaker summary agent.
        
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
        
        logger.info(f"Speaker summary agent initialized with {model}")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Generate summaries for each speaker.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with speaker summaries
        """
        logger.info("Starting speaker summarization")
        
        if not state.transcripts_by_speaker:
            error_msg = "No transcripts organized by speaker"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
        
        try:
            speaker_summaries = []
            
            for speaker, transcripts in state.transcripts_by_speaker.items():
                logger.info(f"Summarizing {speaker}")
                
                # Extract utterances
                utterances = [t.text for t in transcripts if t.text and t.text != "[TRANSCRIPTION FAILED]"]
                
                if not utterances:
                    logger.warning(f"No valid utterances for {speaker}")
                    state.add_warning(f"No valid transcripts for {speaker}")
                    continue
                
                # Calculate statistics
                total_duration = sum(t.end - t.start for t in transcripts)
                
                try:
                    # Generate summary using LLM
                    summary_result = self.llm.summarize_speaker(
                        speaker=speaker,
                        utterances=utterances,
                        context=state.metadata.get("meeting_context")
                    )
                    
                    # Create SpeakerSummary object
                    speaker_summary = SpeakerSummary(
                        speaker=speaker,
                        utterance_count=len(utterances),
                        total_duration=total_duration,
                        summary=summary_result.get("summary", ""),
                        action_items=summary_result.get("action_items", []),
                        key_points=summary_result.get("key_points", [])
                    )
                    
                    speaker_summaries.append(speaker_summary)
                    logger.info(f"Generated summary for {speaker}: {len(utterances)} utterances")
                    
                except Exception as e:
                    logger.error(f"Failed to summarize {speaker}: {e}")
                    state.add_warning(f"Failed to summarize {speaker}: {e}")
                    
                    # Create fallback summary
                    speaker_summary = SpeakerSummary(
                        speaker=speaker,
                        utterance_count=len(utterances),
                        total_duration=total_duration,
                        summary=f"{speaker} contributed {len(utterances)} statements to the discussion.",
                        action_items=[],
                        key_points=[]
                    )
                    speaker_summaries.append(speaker_summary)
            
            state.speaker_summaries = speaker_summaries
            
            # Update metadata
            state.metadata["models_used"]["summarization"] = self.llm.model
            
            logger.info(f"Speaker summarization complete: {len(speaker_summaries)} summaries generated")
            
            return state
            
        except Exception as e:
            error_msg = f"Speaker summarization failed: {str(e)}"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
