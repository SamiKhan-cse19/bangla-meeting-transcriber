"""
Complete example demonstrating all features of the meeting transcriber.
"""
import sys
from pathlib import Path
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.state import MeetingState
from graph.workflow import create_workflow
from utils.visualization import (
    generate_workflow_report,
    export_statistics_json,
    create_speaker_timeline_text,
    format_speaker_statistics,
    visualize_workflow_dag
)
from utils.io import save_text, ensure_directory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_complete_example(audio_path: str, output_base_dir: str = "data/examples"):
    """
    Run a complete example with all features demonstrated.
    
    Args:
        audio_path: Path to audio file
        output_base_dir: Base directory for outputs
    """
    
    print("\n" + "=" * 70)
    print("MEETING TRANSCRIBER - COMPLETE EXAMPLE")
    print("=" * 70 + "\n")
    
    # =========================================================================
    # STEP 1: Configuration
    # =========================================================================
    print("📋 Step 1: Loading Configuration...")
    
    config = {
        "diarization": {
            "model_name": "pyannote/speaker-diarization-3.1",
            "auth_token": None,  # Will use HF_AUTH_TOKEN from environment
            "device": "cpu",
            "use_cache": True
        },
        "segmentation": {
            "min_segment_duration": 1.0,
            "max_segment_duration": 30.0,
            "merge_gap_threshold": 0.5,
            "output_dir": "data/segments"
        },
        "transcription": {
            "whisper_model": "tiny",  # Use tiny for quick demo
            "whisper_implementation": "faster",
            "device": "cpu",
            "quality_threshold": 0.6,
            "use_cache": True
        },
        "speaker_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "meeting_summary": {
            "ollama_url": "http://localhost:11434",
            "model": "gemma2:9b",
            "temperature": 0.3
        },
        "quality_control": {
            "min_transcript_length": 10,
            "min_summary_length": 50,
            "max_speaker_imbalance_ratio": 10.0,
            "empty_transcript_threshold": 0.3
        }
    }
    
    print("✓ Configuration loaded\n")
    
    # =========================================================================
    # STEP 2: Initialize Workflow
    # =========================================================================
    print("🔧 Step 2: Initializing Workflow...")
    
    workflow = create_workflow(config)
    print("✓ Workflow created\n")
    
    # Visualize workflow structure
    print("📊 Workflow Structure:")
    print(visualize_workflow_dag({}))
    
    # =========================================================================
    # STEP 3: Create Initial State
    # =========================================================================
    print("\n🎯 Step 3: Creating Initial State...")
    
    state = MeetingState(
        audio_path=audio_path,
        cache_dir="data/cache"
    )
    state.metadata["meeting_context"] = "Example Meeting Transcription"
    
    print(f"✓ State created for: {audio_path}\n")
    
    # =========================================================================
    # STEP 4: Run Workflow
    # =========================================================================
    print("🚀 Step 4: Running Workflow...\n")
    print("-" * 70)
    
    try:
        final_state = workflow.run(state)
        print("-" * 70)
        print("\n✓ Workflow completed successfully!\n")
        
    except Exception as e:
        print(f"\n❌ Workflow failed: {e}\n")
        return
    
    # =========================================================================
    # STEP 5: Display Results
    # =========================================================================
    print("📊 Step 5: Processing Results...\n")
    
    # Generate workflow report
    state_dict = final_state.to_dict()
    report = generate_workflow_report(state_dict)
    print(report)
    print()
    
    # Display speaker timeline
    if final_state.segments:
        timeline = create_speaker_timeline_text(final_state.segments)
        print(timeline)
        print()
    
    # Display speaker statistics
    if final_state.speaker_summaries:
        speaker_summary_dicts = [
            {
                "speaker": s.speaker,
                "utterance_count": s.utterance_count,
                "total_duration": s.total_duration,
                "action_items": s.action_items,
                "key_points": s.key_points
            }
            for s in final_state.speaker_summaries
        ]
        stats = format_speaker_statistics(speaker_summary_dicts)
        print(stats)
        print()
    
    # =========================================================================
    # STEP 6: Save Outputs
    # =========================================================================
    print("💾 Step 6: Saving Outputs...\n")
    
    # Create output directory
    output_dir = Path(output_base_dir) / final_state.meeting_id
    ensure_directory(output_dir)
    
    # Save workflow report
    report_path = output_dir / "workflow_report.txt"
    save_text(report, str(report_path))
    print(f"✓ Saved workflow report: {report_path}")
    
    # Save statistics JSON
    stats_path = output_dir / "statistics.json"
    export_statistics_json(state_dict, str(stats_path))
    print(f"✓ Saved statistics: {stats_path}")
    
    # Save meeting summary
    if final_state.meeting_summary:
        summary_path = output_dir / "meeting_summary.md"
        save_text(final_state.meeting_summary, str(summary_path))
        print(f"✓ Saved meeting summary: {summary_path}")
    
    # Save full transcript
    if final_state.transcripts:
        transcript_lines = ["# Full Meeting Transcript\n"]
        
        current_speaker = None
        for transcript in final_state.transcripts:
            if transcript.speaker != current_speaker:
                transcript_lines.append(f"\n## {transcript.speaker}\n")
                current_speaker = transcript.speaker
            
            timestamp = f"[{transcript.start:.1f}s - {transcript.end:.1f}s]"
            transcript_lines.append(f"{timestamp} {transcript.text}\n")
        
        transcript_path = output_dir / "full_transcript.txt"
        save_text("".join(transcript_lines), str(transcript_path))
        print(f"✓ Saved full transcript: {transcript_path}")
    
    # Save speaker summaries
    if final_state.speaker_summaries:
        for summary in final_state.speaker_summaries:
            speaker_file = output_dir / f"{summary.speaker.lower().replace(' ', '_')}_summary.txt"
            
            summary_text = [
                f"# {summary.speaker} Summary\n",
                f"\n## Overview",
                f"\n{summary.summary}\n",
            ]
            
            if summary.key_points:
                summary_text.append("\n## Key Points")
                for point in summary.key_points:
                    summary_text.append(f"\n- {point}")
            
            if summary.action_items:
                summary_text.append("\n\n## Action Items")
                for item in summary.action_items:
                    summary_text.append(f"\n- {item}")
            
            summary_text.append(f"\n\n---")
            summary_text.append(f"\nUtterances: {summary.utterance_count}")
            summary_text.append(f"\nTotal Duration: {summary.total_duration:.1f}s")
            
            save_text("".join(summary_text), str(speaker_file))
            print(f"✓ Saved {summary.speaker} summary: {speaker_file}")
    
    print()
    
    # =========================================================================
    # STEP 7: Summary
    # =========================================================================
    print("=" * 70)
    print("✅ EXAMPLE COMPLETE!")
    print("=" * 70)
    print(f"\n📁 All outputs saved to: {output_dir}")
    print(f"\n⏱️  Total processing time: {final_state.get_processing_duration():.2f}s")
    
    if final_state.metadata.get('total_speakers'):
        print(f"👥 Speakers detected: {final_state.metadata['total_speakers']}")
    
    if final_state.transcripts:
        print(f"📝 Transcript segments: {len(final_state.transcripts)}")
    
    if final_state.errors:
        print(f"\n⚠️  Errors: {len(final_state.errors)}")
    
    if final_state.warnings:
        print(f"⚠️  Warnings: {len(final_state.warnings)}")
    
    print("\n" + "=" * 70 + "\n")
    
    # Return output directory for further processing
    return output_dir


def main():
    """Main entry point for the example."""
    
    # Check for audio file argument
    if len(sys.argv) < 2:
        print("Usage: python complete_example.py <path_to_audio_file>")
        print("\nExample:")
        print("  python complete_example.py data/raw_audio/meeting.mp3")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    # Verify file exists
    if not Path(audio_path).exists():
        print(f"❌ Error: Audio file not found: {audio_path}")
        sys.exit(1)
    
    # Run the example
    try:
        output_dir = run_complete_example(audio_path)
        print(f"\n🎉 Success! Check the outputs in: {output_dir}\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user\n")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
