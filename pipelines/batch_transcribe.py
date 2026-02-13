"""
Batch processing script for transcribing multiple meetings.
"""
import sys
import argparse
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.batch import BatchProcessor, create_batch_report
from utils.io import load_yaml


def setup_logging(level=logging.INFO):
    """Setup logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_config_from_files():
    """Load configuration from YAML files."""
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
        diar_config = load_yaml(str(diarization_file))
        config["diarization"] = {
            "model_name": diar_config["model"]["name"],
            "auth_token": diar_config["model"].get("auth_token"),
            "device": diar_config["model"]["device"],
            "use_cache": diar_config["cache"]["enabled"]
        }
    
    # Load segmentation defaults
    config["segmentation"] = {
        "min_segment_duration": 1.0,
        "max_segment_duration": 30.0,
        "merge_gap_threshold": 0.5,
        "output_dir": "data/segments"
    }
    
    # Load transcription config
    transcription_file = config_dir / "transcription.yaml"
    if transcription_file.exists():
        trans_config = load_yaml(str(transcription_file))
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
        llm_config = load_yaml(str(llm_file))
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
    
    # Quality control defaults
    config["quality_control"] = {
        "min_transcript_length": 10,
        "min_summary_length": 50,
        "max_speaker_imbalance_ratio": 10.0,
        "empty_transcript_threshold": 0.3
    }
    
    return config


def main():
    """Main entry point for batch processing."""
    parser = argparse.ArgumentParser(
        description="Batch process multiple meeting recordings"
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--directory",
        help="Directory containing audio files"
    )
    input_group.add_argument(
        "--files",
        nargs="+",
        help="List of audio files to process"
    )
    
    # Processing options
    parser.add_argument(
        "--pattern",
        default="*.mp3",
        help="File pattern for directory mode (default: *.mp3)"
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search directory recursively"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir",
        default="data/batch_outputs",
        help="Output directory (default: data/batch_outputs)"
    )
    parser.add_argument(
        "--cache-dir",
        default="data/cache",
        help="Cache directory (default: data/cache)"
    )
    
    # Other options
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level)
    
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 70)
    logger.info("BATCH MEETING TRANSCRIBER")
    logger.info("=" * 70)
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config_from_files()
    
    # Create batch processor
    logger.info(f"Creating batch processor with {args.workers} workers...")
    processor = BatchProcessor(
        config=config,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        max_workers=args.workers
    )
    
    # Process files
    try:
        if args.directory:
            logger.info(f"Processing directory: {args.directory}")
            logger.info(f"Pattern: {args.pattern}, Recursive: {args.recursive}")
            
            results = processor.process_directory(
                directory=args.directory,
                pattern=args.pattern,
                recursive=args.recursive
            )
        else:
            logger.info(f"Processing {len(args.files)} files")
            results = processor.process_batch(args.files)
        
        # Generate and display report
        logger.info("\n" + "=" * 70)
        report = create_batch_report(results)
        print("\n" + report)
        
        # Calculate success rate
        successful = sum(1 for r in results if r.get("status") == "success")
        success_rate = (successful / len(results) * 100) if results else 0
        
        logger.info(f"\nSuccess rate: {success_rate:.1f}%")
        logger.info(f"Results saved to: {args.output_dir}")
        
        # Exit with appropriate code
        if successful == len(results):
            sys.exit(0)
        elif successful > 0:
            sys.exit(1)  # Partial success
        else:
            sys.exit(2)  # Total failure
            
    except KeyboardInterrupt:
        logger.warning("\n\nProcess interrupted by user")
        sys.exit(130)
        
    except Exception as e:
        logger.error(f"\n\nBatch processing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
