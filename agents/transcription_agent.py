"""
Transcription Agent - Transcribes audio segments to text.
Intelligently selects between Whisper and other models based on audio quality.
"""
import logging
import pickle
from pathlib import Path
from typing import List, Optional
from graph.state import MeetingState, TranscriptSegment
from models.transcription.whisper_wrapper import WhisperWrapper

logger = logging.getLogger(__name__)


class TranscriptionAgent:
    """Agent responsible for speech-to-text transcription."""
    
    def __init__(
        self,
        whisper_model: str = "base",
        whisper_implementation: str = "faster",
        device: str = "cpu",
        quality_threshold: float = 0.6,
        use_cache: bool = True
    ):
        """
        Initialize the transcription agent.
        
        Args:
            whisper_model: Whisper model size
            whisper_implementation: Which Whisper implementation to use
            device: Device to run on
            quality_threshold: Audio quality threshold for model selection
            use_cache: Whether to cache transcription results
        """
        self.quality_threshold = quality_threshold
        self.use_cache = use_cache
        
        # Initialize Whisper (primary model)
        self.whisper = WhisperWrapper(
            model_size=whisper_model,
            implementation=whisper_implementation,
            device=device
        )
        
        logger.info("Transcription agent initialized with Whisper")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Transcribe all audio segments.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with transcriptions
        """
        logger.info("Starting transcription")
        
        if not state.segments or not state.segment_audio_paths:
            error_msg = "No segments found for transcription"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
        
        # Check cache first
        if self.use_cache and state.cache_dir:
            cache_path = Path(state.cache_dir) / f"{state.meeting_id}_transcripts.pkl"
            if cache_path.exists():
                logger.info(f"Loading cached transcripts from {cache_path}")
                try:
                    with open(cache_path, 'rb') as f:
                        cached_transcripts = pickle.load(f)
                    state.transcripts = [
                        TranscriptSegment(**t) for t in cached_transcripts
                    ]
                    state.transcription_cache_path = str(cache_path)
                    self._organize_by_speaker(state)
                    logger.info(f"Loaded {len(state.transcripts)} cached transcripts")
                    return state
                except Exception as e:
                    logger.warning(f"Failed to load cache: {e}")
        
        try:
            transcripts = []
            
            # Determine which model to use based on audio quality
            audio_quality = state.metadata.get("audio_quality")
            use_whisper = self._should_use_whisper(audio_quality)
            
            model_name = "whisper" if use_whisper else "whisper"  # Can add Gemma later
            logger.info(f"Using {model_name} for transcription")
            
            # Transcribe each segment
            for i, (segment, audio_path) in enumerate(zip(state.segments, state.segment_audio_paths)):
                logger.info(f"Transcribing segment {i+1}/{len(state.segments)}")
                
                try:
                    result = self.whisper.transcribe(audio_path)
                    
                    transcript = TranscriptSegment(
                        speaker=segment["speaker"],
                        start=segment["start"],
                        end=segment["end"],
                        text=result["text"].strip(),
                        confidence=self._extract_confidence(result),
                        model_used=model_name
                    )
                    
                    transcripts.append(transcript)
                    
                except Exception as e:
                    logger.error(f"Failed to transcribe segment {i}: {e}")
                    state.add_warning(f"Segment {i} transcription failed: {e}")
                    
                    # Add empty transcript to maintain alignment
                    transcript = TranscriptSegment(
                        speaker=segment["speaker"],
                        start=segment["start"],
                        end=segment["end"],
                        text="[TRANSCRIPTION FAILED]",
                        confidence=0.0,
                        model_used=model_name
                    )
                    transcripts.append(transcript)
            
            state.transcripts = transcripts
            
            # Track models used
            if model_name not in state.metadata["models_used"]["transcription"]:
                state.metadata["models_used"]["transcription"].append(model_name)
            
            # Organize by speaker
            self._organize_by_speaker(state)
            
            logger.info(f"Transcription complete: {len(transcripts)} segments transcribed")
            
            # Save to cache
            if self.use_cache and state.cache_dir:
                cache_path = Path(state.cache_dir) / f"{state.meeting_id}_transcripts.pkl"
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Convert to dict for pickling
                transcript_dicts = [
                    {
                        "speaker": t.speaker,
                        "start": t.start,
                        "end": t.end,
                        "text": t.text,
                        "confidence": t.confidence,
                        "model_used": t.model_used
                    }
                    for t in transcripts
                ]
                
                with open(cache_path, 'wb') as f:
                    pickle.dump(transcript_dicts, f)
                state.transcription_cache_path = str(cache_path)
                logger.info(f"Cached transcripts to {cache_path}")
            
            return state
            
        except Exception as e:
            error_msg = f"Transcription failed: {str(e)}"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
    
    def _should_use_whisper(self, audio_quality: Optional[float]) -> bool:
        """
        Decide whether to use Whisper based on audio quality.
        
        Args:
            audio_quality: Audio quality score (0-1)
            
        Returns:
            True if Whisper should be used
        """
        # If quality is unknown or low, use Whisper (more robust)
        if audio_quality is None or audio_quality < self.quality_threshold:
            return True
        
        # For high quality audio, could use faster model (Gemma)
        # For now, always use Whisper
        return True
    
    def _extract_confidence(self, result: dict) -> Optional[float]:
        """
        Extract confidence score from transcription result.
        
        Args:
            result: Transcription result dictionary
            
        Returns:
            Confidence score or None
        """
        if "segments" in result and result["segments"]:
            # Average confidence across segments
            confidences = [
                seg.get("confidence", 0.0)
                for seg in result["segments"]
                if seg.get("confidence") is not None
            ]
            if confidences:
                return sum(confidences) / len(confidences)
        
        return None
    
    def _organize_by_speaker(self, state: MeetingState):
        """
        Organize transcripts by speaker.
        
        Args:
            state: Meeting state to update
        """
        transcripts_by_speaker = {}
        
        for transcript in state.transcripts:
            speaker = transcript.speaker
            if speaker not in transcripts_by_speaker:
                transcripts_by_speaker[speaker] = []
            transcripts_by_speaker[speaker].append(transcript)
        
        state.transcripts_by_speaker = transcripts_by_speaker
        logger.info(f"Organized transcripts for {len(transcripts_by_speaker)} speakers")
