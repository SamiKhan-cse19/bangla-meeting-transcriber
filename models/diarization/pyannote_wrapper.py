"""
Wrapper for pyannote.audio speaker diarization.
Provides a clean interface for the diarization agent.
"""
from typing import List, Dict, Optional
import torch
import torchaudio
from pyannote.audio import Pipeline
import logging

logger = logging.getLogger(__name__)

def convert_to_wav_16k(input_path, output_path):
    waveform, sr = torchaudio.load(input_path)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        waveform = resampler(waveform)

    torchaudio.save(output_path, waveform, 16000)

class PyannoteWrapper:
    """Wrapper for pyannote.audio speaker diarization pipeline."""
    
    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        use_auth_token: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the pyannote pipeline.
        
        Args:
            model_name: Hugging Face model identifier
            use_auth_token: Hugging Face authentication token (required for some models)
            device: Device to run on ('cuda', 'cpu', or None for auto-detect)
        """
        self.model_name = model_name
        
        # Auto-detect device if not specified
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        logger.info(f"Initializing pyannote pipeline on {self.device}")
        
        try:
            self.pipeline = Pipeline.from_pretrained(
                model_name,
                token=use_auth_token
            )
            
            # Move to device
            if self.device == "cuda":
                self.pipeline = self.pipeline.to(torch.device("cuda"))
                
        except Exception as e:
            logger.error(f"Failed to load pyannote pipeline: {e}")
            raise
    
    def diarize(
        self,
        audio_path: str,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        min_duration_off: float = 0.0
    ) -> List[Dict]:
        """
        Perform speaker diarization on an audio file.
        
        Args:
            audio_path: Path to audio file
            min_speakers: Minimum number of speakers (None for auto)
            max_speakers: Maximum number of speakers (None for auto)
            min_duration_off: Minimum duration of silence between segments
            
        Returns:
            List of diarization segments with speaker labels and timestamps
        """

        # Ensure audio is in 16kHz mono WAV format
        if not audio_path.endswith(".wav"):
            wav_path = audio_path.rsplit(".", 1)[0] + "_converted.wav"
            logger.info(f"Converting {audio_path} to 16kHz mono WAV format at {wav_path}")
            convert_to_wav_16k(audio_path, wav_path)
            audio_path = wav_path

        logger.info(f"Starting diarization for {audio_path}")
        
        try:
            # Run diarization
            diarization = self.pipeline(
                audio_path,
                min_speakers=min_speakers,
                max_speakers=max_speakers
            )

            annotation = diarization.speaker_diarization
            
            # Convert to list of dictionaries
            segments = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                segment = {
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end,
                    "duration": turn.end - turn.start
                }
                segments.append(segment)
            
            logger.info(f"Diarization complete: {len(segments)} segments, "
                       f"{len(set(s['speaker'] for s in segments))} speakers")
            
            return segments
            
        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            raise
    
    def get_speaker_statistics(self, segments: List[Dict]) -> Dict[str, Dict]:
        """
        Calculate statistics for each speaker.
        
        Args:
            segments: List of diarization segments
            
        Returns:
            Dictionary mapping speaker IDs to their statistics
        """
        stats = {}
        
        for segment in segments:
            speaker = segment["speaker"]
            
            if speaker not in stats:
                stats[speaker] = {
                    "total_duration": 0.0,
                    "segment_count": 0,
                    "segments": []
                }
            
            stats[speaker]["total_duration"] += segment["duration"]
            stats[speaker]["segment_count"] += 1
            stats[speaker]["segments"].append(segment)
        
        return stats
    
    def merge_short_segments(
        self,
        segments: List[Dict],
        min_duration: float = 1.0
    ) -> List[Dict]:
        """
        Merge very short segments with adjacent segments from the same speaker.
        
        Args:
            segments: List of diarization segments
            min_duration: Minimum duration for a segment
            
        Returns:
            List of merged segments
        """
        if not segments:
            return segments
        
        merged = []
        current = segments[0].copy()
        
        for segment in segments[1:]:
            # If same speaker and gap is small, merge
            if (segment["speaker"] == current["speaker"] and
                segment["start"] - current["end"] < 0.5):
                current["end"] = segment["end"]
                current["duration"] = current["end"] - current["start"]
            else:
                # Only keep if duration is sufficient
                if current["duration"] >= min_duration:
                    merged.append(current)
                current = segment.copy()
        
        # Add last segment
        if current["duration"] >= min_duration:
            merged.append(current)
        
        logger.info(f"Merged {len(segments)} segments into {len(merged)} segments")
        return merged

if __name__ == "__main__":
    # Example usage
    diarizer = PyannoteWrapper(
        model_name="pyannote/speaker-diarization-3.1",
        use_auth_token="your_hf_token_here",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    segments = diarizer.diarize("data/downloads/test_audio_1.mp3")
    stats = diarizer.get_speaker_statistics(segments)
    merged_segments = diarizer.merge_short_segments(segments, min_duration=1.0)
    
    print(stats)
    print(merged_segments)