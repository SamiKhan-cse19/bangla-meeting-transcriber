"""
Main pipeline runner for the meeting transcriber.
Loads configuration and executes the workflow.
"""
import os
import sys
import yaml
import logging
import logging.config
from pathlib import Path
from datetime import datetime
import json
import argparse

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.state import MeetingState
from graph.workflow import create_workflow


def setup_logging(config_path: str = "config/logging.yaml"):
    """Setup logging configuration."""
    config_file = Path(__file__).parent.parent / config_path
    
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        # Create logs directory
        Path("logs").mkdir(exist_ok=True)
        
        logging.config.dictConfig(config)
    else:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )


def load_config() -> dict:
    """Load all configuration files."""
    config_dir = Path(__file__).parent.parent / "config"
    
    config = {
        "diarization": {},
        "segmentation": {},
        "transcription": {},
        "speaker_summary": {},
        "meeting_summary": {},
        "quality_control": {}
    }
    
    # Load diarization config
    diarization_file = config_dir / "diarization.yaml"
    if diarization_file.exists():
        with open(diarization_file, 'r') as f:
            diar_config = yaml.safe_load(f)
        
        config["diarization"] = {
            "model_name": diar_config["model"]["name"],
            "auth_token": diar_config["model"]["auth_token"] or os.getenv("HF_AUTH_TOKEN"),
            "device": diar_config["model"]["device"],
            "use_cache": diar_config["cache"]["enabled"]
        }
    
    # Load segmentation config
    config["segmentation"] = {
        "min_segment_duration": 1.0,
        "max_segment_duration": 30.0,
        "merge_gap_threshold": 0.5,
        "output_dir": "data/segments"
    }
    
    # Load transcription config
    transcription_file = config_dir / "transcription.yaml"
    if transcription_file.exists():
        with open(transcription_file, 'r') as f:
            trans_config = yaml.safe_load(f)
        
        config["transcription"] = {
            "whisper_model": trans_config["whisper"]["model_size"],
            "whisper_implementation": trans_config["whisper"]["implementation"],
            "device": trans_config["whisper"]["device"],
            "quality_threshold": trans_config["settings"]["quality_threshold"],
            "use_cache": trans_config["cache"]["enabled"]
        }
    
    # Load LLM config
    llm_file = config_dir / "llm.yaml"
    if llm_file.exists():
        with open(llm_file, 'r') as f:
            llm_config = yaml.safe_load(f)
        
        config["speaker_summary"] = {
            "ollama_url": llm_config["ollama"]["base_url"],
            "model": llm_config["ollama"]["model"],
            "temperature": llm_config["speaker_summary"]["temperature"]
        }
        
        config["meeting_summary"] = {
            "ollama_url": llm_config["ollama"]["base_url"],
            "model": llm_config["ollama"]["model"],
            "temperature": llm_config["meeting_summary"]["temperature"]
        }
    
    # Quality control config
    config["quality_control"] = {
        "min_transcript_length": 10,
        "min_summary_length": 50,
        "max_speaker_imbalance_ratio": 10.0,
        "empty_transcript_threshold": 0.3
    }
    
    return config


def save_results(state: MeetingState, output_dir: Path):
    """Save all results to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save meeting summary
    if state.meeting_summary:
        summary_file = output_dir / "meeting_summary.md"
        with open(summary_file, 'w') as f:
            f.write(state.meeting_summary)
        print(f"✓ Saved meeting summary to {summary_file}")
    
    # Save full transcript
    if state.transcripts:
        transcript_file = output_dir / "full_transcript.txt"
        with open(transcript_file, 'w') as f:
            f.write("# Full Meeting Transcript\n\n")
            
            current_speaker = None
            for transcript in state.transcripts:
                if transcript.speaker != current_speaker:
                    f.write(f"\n## {transcript.speaker}\n\n")
                    current_speaker = transcript.speaker
                
                timestamp = f"[{transcript.start:.1f}s - {transcript.end:.1f}s]"
                f.write(f"{timestamp} {transcript.text}\n")
        
        print(f"✓ Saved full transcript to {transcript_file}")
    
    # Save structured JSON output
    output_data = {
        "meeting_id": state.meeting_id,
        "audio_path": state.audio_path,
        "processing_duration": state.get_processing_duration(),
        "metadata": state.metadata,
        "executive_summary": state.executive_summary,
        "decisions": state.decisions,
        "action_items": state.action_items,
        "open_questions": state.open_questions,
        "speaker_summaries": [
            {
                "speaker": s.speaker,
                "utterance_count": s.utterance_count,
                "total_duration": s.total_duration,
                "summary": s.summary,
                "key_points": s.key_points,
                "action_items": s.action_items
            }
            for s in (state.speaker_summaries or [])
        ],
        "errors": state.errors,
        "warnings": state.warnings
    }
    
    json_file = output_dir / "results.json"
    with open(json_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✓ Saved JSON results to {json_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Meeting Transcriber Pipeline")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--output-dir", default="data/summaries", help="Output directory")
    parser.add_argument("--meeting-context", help="Optional meeting context/title")
    parser.add_argument("--cache-dir", default="data/cache", help="Cache directory")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Meeting Transcriber Pipeline")
    logger.info("=" * 60)
    
    # Verify audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        logger.error(f"Audio file not found: {audio_path}")
        sys.exit(1)
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config()
    
    # Create initial state
    logger.info(f"Processing: {audio_path}")
    state = MeetingState(
        audio_path=str(audio_path),
        cache_dir=args.cache_dir
    )
    
    if args.meeting_context:
        state.metadata["meeting_context"] = args.meeting_context
    
    # Create and run workflow
    logger.info("Creating workflow...")
    workflow = create_workflow(config)
    
    logger.info("Starting processing...")
    final_state = workflow.run(state)
    
    # Check for errors
    if final_state.errors:
        logger.error(f"Processing completed with {len(final_state.errors)} errors:")
        for error in final_state.errors:
            logger.error(f"  - {error}")
    
    if final_state.warnings:
        logger.warning(f"Processing completed with {len(final_state.warnings)} warnings:")
        for warning in final_state.warnings:
            logger.warning(f"  - {warning}")
    
    # Save results
    meeting_id = final_state.meeting_id
    output_dir = Path(args.output_dir) / meeting_id
    
    logger.info(f"Saving results to {output_dir}...")
    save_results(final_state, output_dir)
    
    # Print summary
    logger.info("=" * 60)
    logger.info("Processing Complete!")
    logger.info("=" * 60)
    logger.info(f"Meeting ID: {meeting_id}")
    logger.info(f"Duration: {final_state.metadata.get('total_duration', 0):.1f}s")
    logger.info(f"Speakers: {final_state.metadata.get('total_speakers', 0)}")
    logger.info(f"Segments: {len(final_state.transcripts or [])}")
    logger.info(f"Processing time: {final_state.get_processing_duration():.1f}s")
    logger.info(f"Output: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
