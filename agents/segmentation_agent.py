"""
Segmentation Agent - Processes diarization output into manageable audio segments.
Merges tiny segments, enforces max duration, normalizes speaker labels.
"""
import logging
from pathlib import Path
from typing import List, Dict
from pydub import AudioSegment
from graph.state import MeetingState

logger = logging.getLogger(__name__)


class SegmentationAgent:
    """Agent responsible for audio segmentation based on diarization."""
    
    def __init__(
        self,
        min_segment_duration: float = 1.0,
        max_segment_duration: float = 30.0,
        merge_gap_threshold: float = 0.5,
        output_dir: str = "data/segments"
    ):
        """
        Initialize the segmentation agent.
        
        Args:
            min_segment_duration: Minimum duration for a segment (seconds)
            max_segment_duration: Maximum duration for a segment (seconds)
            merge_gap_threshold: Maximum gap to merge segments (seconds)
            output_dir: Directory to save segment audio files
        """
        self.min_segment_duration = min_segment_duration
        self.max_segment_duration = max_segment_duration
        self.merge_gap_threshold = merge_gap_threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Segmentation agent initialized")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Process diarization segments into audio segments.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with segmentation results
        """
        logger.info("Starting segmentation")
        
        if not state.diarization:
            error_msg = "No diarization results found"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
        
        try:
            # Load the audio file
            audio = AudioSegment.from_file(state.audio_path)
            
            # Convert diarization segments to dict format
            segments = [
                {
                    "speaker": seg.speaker,
                    "start": seg.start,
                    "end": seg.end,
                    "duration": seg.duration
                }
                for seg in state.diarization
            ]
            
            # Merge short segments
            merged_segments = self._merge_short_segments(segments)
            
            # Split long segments
            final_segments = self._split_long_segments(merged_segments)
            
            # Normalize speaker labels
            final_segments = self._normalize_speaker_labels(final_segments)
            
            # Export segment audio files
            segment_paths = self._export_segments(audio, final_segments, state.meeting_id)
            
            # Update state
            state.segments = final_segments
            state.segment_audio_paths = segment_paths
            
            logger.info(f"Segmentation complete: {len(final_segments)} segments created")
            
            return state
            
        except Exception as e:
            error_msg = f"Segmentation failed: {str(e)}"
            logger.error(error_msg)
            state.add_error(error_msg)
            return state
    
    def _merge_short_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Merge very short segments with adjacent segments from the same speaker.
        
        Args:
            segments: List of diarization segments
            
        Returns:
            List of merged segments
        """
        if not segments:
            return segments
        
        merged = []
        current = segments[0].copy()
        
        for segment in segments[1:]:
            gap = segment["start"] - current["end"]
            same_speaker = segment["speaker"] == current["speaker"]
            small_gap = gap < self.merge_gap_threshold
            
            # Merge if same speaker and small gap
            if same_speaker and small_gap:
                current["end"] = segment["end"]
                current["duration"] = current["end"] - current["start"]
            else:
                # Only keep if duration is sufficient or unavoidable
                if current["duration"] >= self.min_segment_duration or len(merged) == 0:
                    merged.append(current)
                elif merged:
                    # Merge with previous segment if too short
                    merged[-1]["end"] = current["end"]
                    merged[-1]["duration"] = merged[-1]["end"] - merged[-1]["start"]
                
                current = segment.copy()
        
        # Add last segment
        if current["duration"] >= self.min_segment_duration or not merged:
            merged.append(current)
        elif merged:
            merged[-1]["end"] = current["end"]
            merged[-1]["duration"] = merged[-1]["end"] - merged[-1]["start"]
        
        logger.info(f"Merged {len(segments)} segments into {len(merged)} segments")
        return merged
    
    def _split_long_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Split segments that exceed max duration.
        
        Args:
            segments: List of segments
            
        Returns:
            List of segments with long ones split
        """
        result = []
        
        for segment in segments:
            if segment["duration"] <= self.max_segment_duration:
                result.append(segment)
            else:
                # Split into multiple segments
                num_splits = int(segment["duration"] / self.max_segment_duration) + 1
                split_duration = segment["duration"] / num_splits
                
                for i in range(num_splits):
                    split_segment = {
                        "speaker": segment["speaker"],
                        "start": segment["start"] + (i * split_duration),
                        "end": segment["start"] + ((i + 1) * split_duration),
                        "duration": split_duration
                    }
                    result.append(split_segment)
                
                logger.debug(f"Split segment of {segment['duration']:.2f}s into {num_splits} parts")
        
        return result
    
    def _normalize_speaker_labels(self, segments: List[Dict]) -> List[Dict]:
        """
        Normalize speaker labels to be consistent and readable.
        
        Args:
            segments: List of segments
            
        Returns:
            List of segments with normalized labels
        """
        # Get unique speakers
        unique_speakers = sorted(set(seg["speaker"] for seg in segments))
        
        # Create mapping to normalized labels
        speaker_map = {
            old_label: f"Speaker_{i+1}"
            for i, old_label in enumerate(unique_speakers)
        }
        
        # Apply mapping
        for segment in segments:
            segment["speaker"] = speaker_map[segment["speaker"]]
        
        logger.info(f"Normalized {len(unique_speakers)} speaker labels")
        return segments
    
    def _export_segments(
        self,
        audio: AudioSegment,
        segments: List[Dict],
        meeting_id: str
    ) -> List[str]:
        """
        Export audio segments to individual files.
        
        Args:
            audio: Full audio file
            segments: List of segment definitions
            meeting_id: Meeting identifier
            
        Returns:
            List of paths to exported segment files
        """
        segment_paths = []
        meeting_dir = self.output_dir / meeting_id
        meeting_dir.mkdir(parents=True, exist_ok=True)
        
        for i, segment in enumerate(segments):
            # Extract segment
            start_ms = int(segment["start"] * 1000)
            end_ms = int(segment["end"] * 1000)
            segment_audio = audio[start_ms:end_ms]
            
            # Export to file
            filename = f"segment_{i:04d}_{segment['speaker']}.wav"
            filepath = meeting_dir / filename
            segment_audio.export(filepath, format="wav")
            
            segment_paths.append(str(filepath))
        
        logger.info(f"Exported {len(segment_paths)} audio segments to {meeting_dir}")
        return segment_paths
