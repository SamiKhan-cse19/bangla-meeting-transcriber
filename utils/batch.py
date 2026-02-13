"""
Batch processing utilities for transcribing multiple meetings.
"""
import logging
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json

from graph.state import MeetingState
from graph.workflow import create_workflow
from utils.io import ensure_directory, save_json

logger = logging.getLogger(__name__)


class BatchProcessor:
    """Batch processor for multiple meeting recordings."""
    
    def __init__(
        self,
        config: Dict,
        output_dir: str = "data/batch_outputs",
        cache_dir: str = "data/cache",
        max_workers: int = 1
    ):
        """
        Initialize batch processor.
        
        Args:
            config: Workflow configuration
            output_dir: Directory for outputs
            cache_dir: Directory for cache
            max_workers: Maximum number of parallel workers (1 = sequential)
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.cache_dir = Path(cache_dir)
        self.max_workers = max_workers
        
        # Create workflow once (if not using parallel processing)
        if max_workers == 1:
            self.workflow = create_workflow(config)
        else:
            self.workflow = None
        
        ensure_directory(self.output_dir)
        ensure_directory(self.cache_dir)
        
        logger.info(f"Batch processor initialized with {max_workers} workers")
    
    def process_single(
        self,
        audio_path: str,
        meeting_context: Optional[str] = None
    ) -> Dict:
        """
        Process a single meeting.
        
        Args:
            audio_path: Path to audio file
            meeting_context: Optional context/title
            
        Returns:
            Results dictionary
        """
        logger.info(f"Processing: {audio_path}")
        
        try:
            # Create workflow if needed (for parallel processing)
            workflow = self.workflow or create_workflow(self.config)
            
            # Create state
            state = MeetingState(
                audio_path=audio_path,
                cache_dir=str(self.cache_dir)
            )
            
            if meeting_context:
                state.metadata["meeting_context"] = meeting_context
            
            # Run workflow
            final_state = workflow.run(state)
            
            # Save outputs
            meeting_output_dir = self.output_dir / final_state.meeting_id
            ensure_directory(meeting_output_dir)
            
            # Save meeting summary
            if final_state.meeting_summary:
                summary_path = meeting_output_dir / "meeting_summary.md"
                with open(summary_path, 'w') as f:
                    f.write(final_state.meeting_summary)
            
            # Save full transcript
            if final_state.transcripts:
                transcript_path = meeting_output_dir / "full_transcript.txt"
                with open(transcript_path, 'w') as f:
                    f.write("# Full Meeting Transcript\n\n")
                    
                    current_speaker = None
                    for transcript in final_state.transcripts:
                        if transcript.speaker != current_speaker:
                            f.write(f"\n## {transcript.speaker}\n\n")
                            current_speaker = transcript.speaker
                        
                        timestamp = f"[{transcript.start:.1f}s - {transcript.end:.1f}s]"
                        f.write(f"{timestamp} {transcript.text}\n")
            
            # Save results JSON
            results = {
                "meeting_id": final_state.meeting_id,
                "audio_path": audio_path,
                "status": "success" if not final_state.errors else "completed_with_errors",
                "processing_duration": final_state.get_processing_duration(),
                "metadata": final_state.metadata,
                "executive_summary": final_state.executive_summary,
                "decisions": final_state.decisions,
                "action_items": final_state.action_items,
                "errors": final_state.errors,
                "warnings": final_state.warnings
            }
            
            results_path = meeting_output_dir / "results.json"
            save_json(results, str(results_path))
            
            logger.info(f"✓ Completed: {audio_path}")
            
            return results
            
        except Exception as e:
            logger.error(f"✗ Failed: {audio_path} - {e}")
            
            return {
                "audio_path": audio_path,
                "status": "failed",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def process_batch(
        self,
        audio_files: List[str],
        meeting_contexts: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Process multiple meetings in batch.
        
        Args:
            audio_files: List of audio file paths
            meeting_contexts: Optional list of meeting contexts
            
        Returns:
            List of results dictionaries
        """
        if meeting_contexts is None:
            meeting_contexts = [None] * len(audio_files)
        
        if len(meeting_contexts) != len(audio_files):
            raise ValueError("meeting_contexts must match audio_files length")
        
        logger.info(f"Processing batch of {len(audio_files)} meetings")
        
        results = []
        
        if self.max_workers == 1:
            # Sequential processing
            for audio_file, context in zip(audio_files, meeting_contexts):
                result = self.process_single(audio_file, context)
                results.append(result)
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self.process_single, audio, context): audio
                    for audio, context in zip(audio_files, meeting_contexts)
                }
                
                for future in as_completed(futures):
                    audio_file = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        logger.error(f"Exception for {audio_file}: {e}")
                        results.append({
                            "audio_path": audio_file,
                            "status": "failed",
                            "error": str(e)
                        })
        
        # Save batch summary
        self._save_batch_summary(results)
        
        return results
    
    def process_directory(
        self,
        directory: str,
        pattern: str = "*.mp3",
        recursive: bool = False
    ) -> List[Dict]:
        """
        Process all audio files in a directory.
        
        Args:
            directory: Directory containing audio files
            pattern: File pattern to match
            recursive: Whether to search recursively
            
        Returns:
            List of results dictionaries
        """
        directory_path = Path(directory)
        
        if not directory_path.exists():
            raise ValueError(f"Directory not found: {directory}")
        
        # Find audio files
        if recursive:
            audio_files = list(directory_path.rglob(pattern))
        else:
            audio_files = list(directory_path.glob(pattern))
        
        audio_files = [str(f) for f in audio_files]
        
        logger.info(f"Found {len(audio_files)} audio files in {directory}")
        
        if not audio_files:
            logger.warning("No audio files found")
            return []
        
        # Process batch
        return self.process_batch(audio_files)
    
    def _save_batch_summary(self, results: List[Dict]):
        """
        Save batch processing summary.
        
        Args:
            results: List of results dictionaries
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = self.output_dir / f"batch_summary_{timestamp}.json"
        
        # Calculate statistics
        total = len(results)
        successful = sum(1 for r in results if r.get("status") == "success")
        with_errors = sum(1 for r in results if r.get("status") == "completed_with_errors")
        failed = sum(1 for r in results if r.get("status") == "failed")
        
        total_duration = sum(
            r.get("processing_duration", 0)
            for r in results
            if r.get("processing_duration")
        )
        
        summary = {
            "timestamp": timestamp,
            "statistics": {
                "total": total,
                "successful": successful,
                "completed_with_errors": with_errors,
                "failed": failed,
                "total_processing_time_seconds": total_duration
            },
            "results": results
        }
        
        save_json(summary, str(summary_path))
        
        logger.info(f"Batch summary saved to {summary_path}")
        logger.info(f"Batch complete: {successful}/{total} successful")


def create_batch_report(results: List[Dict]) -> str:
    """
    Create a text report from batch results.
    
    Args:
        results: List of results dictionaries
        
    Returns:
        Formatted report string
    """
    lines = [
        "=" * 70,
        "BATCH PROCESSING REPORT",
        "=" * 70,
        "",
        f"Total Meetings: {len(results)}",
        ""
    ]
    
    # Count by status
    successful = sum(1 for r in results if r.get("status") == "success")
    with_errors = sum(1 for r in results if r.get("status") == "completed_with_errors")
    failed = sum(1 for r in results if r.get("status") == "failed")
    
    lines.extend([
        "STATUS BREAKDOWN:",
        f"  ✓ Successful: {successful}",
        f"  ⚠ With Errors: {with_errors}",
        f"  ✗ Failed: {failed}",
        ""
    ])
    
    # List each meeting
    lines.append("DETAILED RESULTS:")
    lines.append("-" * 70)
    
    for i, result in enumerate(results, 1):
        audio_path = result.get("audio_path", "Unknown")
        status = result.get("status", "unknown")
        meeting_id = result.get("meeting_id", "N/A")
        
        status_symbol = {
            "success": "✓",
            "completed_with_errors": "⚠",
            "failed": "✗"
        }.get(status, "?")
        
        lines.append(f"{i}. {status_symbol} {Path(audio_path).name}")
        lines.append(f"   Meeting ID: {meeting_id}")
        lines.append(f"   Status: {status}")
        
        if result.get("processing_duration"):
            duration = result["processing_duration"]
            lines.append(f"   Duration: {duration:.2f}s")
        
        if result.get("errors"):
            lines.append(f"   Errors: {len(result['errors'])}")
        
        lines.append("")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)


# Example usage function
def example_batch_processing():
    """Example of how to use batch processing."""
    
    # Configuration
    config = {
        "diarization": {"device": "cpu"},
        "segmentation": {},
        "transcription": {"whisper_model": "tiny", "device": "cpu"},
        "speaker_summary": {"model": "gemma2:9b"},
        "meeting_summary": {"model": "gemma2:9b"},
        "quality_control": {}
    }
    
    # Create batch processor
    processor = BatchProcessor(
        config=config,
        output_dir="data/batch_outputs",
        max_workers=1  # Sequential processing
    )
    
    # Process directory
    results = processor.process_directory(
        directory="data/raw_audio",
        pattern="*.mp3",
        recursive=False
    )
    
    # Generate report
    report = create_batch_report(results)
    print(report)
    
    return results
