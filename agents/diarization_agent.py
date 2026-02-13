"""
Diarization Agent - Identifies speakers in the audio.
This is a deterministic agent using pyannote.audio.
"""
import logging
import pickle
from pathlib import Path
from graph.state import MeetingState, DiarizationSegment
from models.diarization.pyannote_wrapper import PyannoteWrapper

logger = logging.getLogger(__name__)


class DiarizationAgent:
    """Agent responsible for speaker diarization."""
    
    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        auth_token: str = None,
        device: str = None,
        use_cache: bool = True
    ):
        """
        Initialize the diarization agent.
        
        Args:
            model_name: Pyannote model name
            auth_token: Hugging Face auth token
            device: Device to run on
            use_cache: Whether to cache diarization results
        """
        self.use_cache = use_cache
        self.diarizer = PyannoteWrapper(
            model_name=model_name,
            use_auth_token=auth_token,
            device=device
        )
        logger.info("Diarization agent initialized")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Execute diarization on the audio file.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with diarization results
        """
        logger.info(f"Starting diarization for {state.audio_path}")
        
        # Check cache first
        if self.use_cache and state.cache_dir:
            cache_path = Path(state.cache_dir) / f"{state.meeting_id}_diarization.pkl"
            if cache_path.exists():
                logger.info(f"Loading cached diarization from {cache_path}")
                try:
                    with open(cache_path, 'rb') as f:
                        cached_segments = pickle.load(f)
                    state.raw_diarization = cached_segments
                    state.diarization = [
                        DiarizationSegment(**seg) for seg in cached_segments
                    ]
                    state.diarization_cache_path = str(cache_path)
                    logger.info(f"Loaded {len(state.diarization)} cached segments")
                    return state
                except Exception as e:
                    logger.warning(f"Failed to load cache: {e}")
        
        # Perform diarization
        try:
            segments = self.diarizer.diarize(
                audio_path=state.audio_path,
                min_speakers=state.metadata.get("min_speakers"),
                max_speakers=state.metadata.get("max_speakers")
            )
            
            # Store raw results
            state.raw_diarization = segments
            
            # Convert to DiarizationSegment objects
            state.diarization = [
                DiarizationSegment(**seg) for seg in segments
            ]
            
            # Calculate speaker statistics
            speaker_stats = self.diarizer.get_speaker_statistics(segments)
            state.metadata["total_speakers"] = len(speaker_stats)
            state.metadata["speaker_stats"] = speaker_stats
            state.metadata["models_used"]["diarization"] = self.diarizer.model_name
            
            # Calculate total meeting duration
            if segments:
                state.metadata["total_duration"] = max(seg["end"] for seg in segments)
            
            logger.info(f"Diarization complete: {len(segments)} segments, "
                       f"{len(speaker_stats)} speakers")
            
            # Save to cache
            if self.use_cache and state.cache_dir:
                cache_path = Path(state.cache_dir) / f"{state.meeting_id}_diarization.pkl"
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump(segments, f)
                state.diarization_cache_path = str(cache_path)
                logger.info(f"Cached diarization to {cache_path}")
            
            return state
            
        except Exception as e:
            error_msg = f"Diarization failed: {str(e)}"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
