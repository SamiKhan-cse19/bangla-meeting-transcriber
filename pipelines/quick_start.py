"""
Quick Start Example - Process a sample meeting recording
"""
import sys
import torch
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.state import MeetingState
from graph.workflow import create_workflow
import logging

# Simple logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def quick_start_example():
    """
    Quick start example for testing the pipeline.
    Uses minimal configuration for fast results.
    """
    
    # Sample configuration with minimal models for testing
    config = {
        "diarization": {
            "model_name": "pyannote/speaker-diarization-3.1",
            "auth_token": None,  # Will use HF_AUTH_TOKEN env var
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "use_cache": True
        },
        "segmentation": {
            "min_segment_duration": 1.0,
            "max_segment_duration": 30.0,
            "merge_gap_threshold": 0.5,
            "output_dir": "data/segments"
        },
        "transcription": {
            "whisper_model": "tiny",  # Tiny model for quick testing
            "whisper_implementation": "faster",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "quality_threshold": 0.6,
            "use_cache": True
        },
        "speaker_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma3n:e2b",
            "temperature": 0.3
        },
        "meeting_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma3n:e2b",
            "temperature": 0.3
        },
        "quality_control": {
            "min_transcript_length": 10,
            "min_summary_length": 50,
            "max_speaker_imbalance_ratio": 10.0,
            "empty_transcript_threshold": 0.3
        }
    }
    
    # Example: Replace with your audio file
    audio_file = "data/raw_audio/sample_meeting.mp3"
    
    if not Path(audio_file).exists():
        print(f"❌ Audio file not found: {audio_file}")
        print("\nPlease place a sample audio file at:")
        print(f"  {audio_file}")
        print("\nOr modify this script to point to your audio file.")
        return
    
    print("🎙️  Meeting Transcriber - Quick Start")
    print("=" * 60)
    
    # Create initial state
    state = MeetingState(
        audio_path=audio_file,
        cache_dir="data/cache"
    )
    state.metadata["meeting_context"] = "Quick Start Demo"
    
    # Create and run workflow
    print("\n📊 Creating workflow...")
    workflow = create_workflow(config)
    
    print("🚀 Starting processing...\n")
    final_state = workflow.run(state)
    
    # Display results
    print("\n" + "=" * 60)
    print("✅ Processing Complete!")
    print("=" * 60)
    
    if final_state.meeting_summary:
        print("\n📝 Meeting Summary:")
        print(final_state.meeting_summary)
    
    if final_state.errors:
        print(f"\n⚠️  Errors: {len(final_state.errors)}")
        for error in final_state.errors[:3]:  # Show first 3
            print(f"  - {error}")
    
    print(f"\n⏱️  Processing time: {final_state.get_processing_duration():.2f}s")
    print(f"👥 Speakers detected: {final_state.metadata.get('total_speakers', 0)}")
    print(f"📊 Segments: {len(final_state.transcripts or [])}")


if __name__ == "__main__":
    quick_start_example()
