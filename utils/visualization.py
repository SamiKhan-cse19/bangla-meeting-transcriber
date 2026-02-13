"""
Visualization utilities for workflow graphs and statistics.
"""
import logging
from typing import Dict, List, Optional
from pathlib import Path
import json

logger = logging.getLogger(__name__)


def generate_workflow_report(state_dict: Dict) -> str:
    """
    Generate a text-based workflow report.
    
    Args:
        state_dict: State dictionary from MeetingState.to_dict()
        
    Returns:
        Formatted report string
    """
    report_lines = [
        "=" * 60,
        "MEETING TRANSCRIPTION WORKFLOW REPORT",
        "=" * 60,
        "",
        f"Meeting ID: {state_dict.get('meeting_id', 'N/A')}",
        f"Audio File: {state_dict.get('audio_path', 'N/A')}",
        "",
        "PROCESSING METRICS",
        "-" * 60,
        f"Processing Duration: {state_dict.get('processing_duration', 0):.2f}s",
        f"Speaker Count: {state_dict.get('speaker_count', 0)}",
        f"Transcript Segments: {state_dict.get('transcript_segments', 0)}",
        "",
    ]
    
    # Add metadata section
    metadata = state_dict.get('metadata', {})
    if metadata:
        report_lines.extend([
            "METADATA",
            "-" * 60,
            f"Total Duration: {metadata.get('total_duration', 0):.1f}s",
            f"Audio Quality: {metadata.get('audio_quality', 'N/A')}",
        ])
        
        models_used = metadata.get('models_used', {})
        if models_used:
            report_lines.append("\nModels Used:")
            report_lines.append(f"  Diarization: {models_used.get('diarization', 'N/A')}")
            report_lines.append(f"  Transcription: {', '.join(models_used.get('transcription', []))}")
            report_lines.append(f"  Summarization: {models_used.get('summarization', 'N/A')}")
        
        report_lines.append("")
    
    # Add errors/warnings
    errors = state_dict.get('errors', [])
    warnings = state_dict.get('warnings', [])
    
    if errors:
        report_lines.extend([
            "ERRORS",
            "-" * 60,
        ])
        for error in errors[:5]:  # Show first 5
            report_lines.append(f"  • {error}")
        if len(errors) > 5:
            report_lines.append(f"  ... and {len(errors) - 5} more")
        report_lines.append("")
    
    if warnings:
        report_lines.extend([
            "WARNINGS",
            "-" * 60,
        ])
        for warning in warnings[:5]:  # Show first 5
            report_lines.append(f"  • {warning}")
        if len(warnings) > 5:
            report_lines.append(f"  ... and {len(warnings) - 5} more")
        report_lines.append("")
    
    report_lines.append("=" * 60)
    
    return "\n".join(report_lines)


def export_statistics_json(state_dict: Dict, output_path: str):
    """
    Export workflow statistics as JSON.
    
    Args:
        state_dict: State dictionary from MeetingState.to_dict()
        output_path: Path to output JSON file
    """
    stats = {
        "meeting_id": state_dict.get("meeting_id"),
        "processing": {
            "duration_seconds": state_dict.get("processing_duration", 0),
            "speaker_count": state_dict.get("speaker_count", 0),
            "segment_count": state_dict.get("transcript_segments", 0)
        },
        "metadata": state_dict.get("metadata", {}),
        "quality": {
            "error_count": len(state_dict.get("errors", [])),
            "warning_count": len(state_dict.get("warnings", [])),
            "errors": state_dict.get("errors", []),
            "warnings": state_dict.get("warnings", [])
        }
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"Exported statistics to {output_path}")


def create_speaker_timeline_text(segments: List[Dict]) -> str:
    """
    Create a text-based timeline visualization of speakers.
    
    Args:
        segments: List of segment dictionaries
        
    Returns:
        ASCII timeline visualization
    """
    if not segments:
        return "No segments to visualize"
    
    lines = [
        "SPEAKER TIMELINE",
        "=" * 60,
        ""
    ]
    
    # Group by speaker
    speakers = {}
    for seg in segments:
        speaker = seg.get('speaker', 'Unknown')
        if speaker not in speakers:
            speakers[speaker] = []
        speakers[speaker].append(seg)
    
    # Create timeline for each speaker
    for speaker, segs in sorted(speakers.items()):
        total_duration = sum(s.get('end', 0) - s.get('start', 0) for s in segs)
        lines.append(f"{speaker}: {len(segs)} segments, {total_duration:.1f}s total")
        
        # Create visual bar
        bar_length = min(50, int(total_duration / 10))
        bar = "█" * bar_length
        lines.append(f"  {bar}")
        lines.append("")
    
    return "\n".join(lines)


def format_speaker_statistics(speaker_summaries: List[Dict]) -> str:
    """
    Format speaker statistics as text.
    
    Args:
        speaker_summaries: List of speaker summary dictionaries
        
    Returns:
        Formatted statistics string
    """
    if not speaker_summaries:
        return "No speaker summaries available"
    
    lines = [
        "SPEAKER STATISTICS",
        "=" * 60,
        ""
    ]
    
    for summary in speaker_summaries:
        speaker = summary.get('speaker', 'Unknown')
        utterances = summary.get('utterance_count', 0)
        duration = summary.get('total_duration', 0)
        action_items = len(summary.get('action_items', []))
        key_points = len(summary.get('key_points', []))
        
        lines.extend([
            f"{speaker}:",
            f"  Utterances: {utterances}",
            f"  Duration: {duration:.1f}s ({duration/60:.1f}m)",
            f"  Action Items: {action_items}",
            f"  Key Points: {key_points}",
            ""
        ])
    
    return "\n".join(lines)


def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """
    Create a simple text progress bar.
    
    Args:
        current: Current progress
        total: Total items
        width: Width of progress bar
        
    Returns:
        Progress bar string
    """
    if total == 0:
        return "[" + " " * width + "] 0%"
    
    progress = current / total
    filled = int(width * progress)
    bar = "=" * filled + " " * (width - filled)
    percentage = int(progress * 100)
    
    return f"[{bar}] {percentage}% ({current}/{total})"


def format_duration_breakdown(metadata: Dict) -> str:
    """
    Format duration breakdown by speaker.
    
    Args:
        metadata: Metadata dictionary containing speaker_stats
        
    Returns:
        Formatted duration breakdown
    """
    speaker_stats = metadata.get('speaker_stats', {})
    
    if not speaker_stats:
        return "No speaker statistics available"
    
    lines = [
        "DURATION BREAKDOWN",
        "=" * 60,
        ""
    ]
    
    total_duration = sum(stats['total_duration'] for stats in speaker_stats.values())
    
    for speaker, stats in sorted(speaker_stats.items()):
        duration = stats['total_duration']
        percentage = (duration / total_duration * 100) if total_duration > 0 else 0
        segment_count = stats['segment_count']
        
        lines.append(f"{speaker}:")
        lines.append(f"  Duration: {duration:.1f}s ({percentage:.1f}%)")
        lines.append(f"  Segments: {segment_count}")
        lines.append(f"  Avg segment: {duration/segment_count:.1f}s")
        lines.append("")
    
    lines.append(f"Total: {total_duration:.1f}s ({total_duration/60:.1f}m)")
    
    return "\n".join(lines)


def visualize_workflow_dag(workflow_structure: Dict) -> str:
    """
    Create ASCII visualization of workflow DAG.
    
    Args:
        workflow_structure: Dictionary describing workflow structure
        
    Returns:
        ASCII DAG visualization
    """
    lines = [
        "WORKFLOW GRAPH",
        "=" * 60,
        "",
        "┌─────────────────┐",
        "│  Audio Input    │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "┌─────────────────┐",
        "│  Diarization    │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "┌─────────────────┐",
        "│  Segmentation   │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "┌─────────────────┐",
        "│  Transcription  │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "┌─────────────────┐",
        "│ Speaker Summary │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "┌─────────────────┐",
        "│ Quality Control │◄─┐",
        "└────────┬────────┘  │",
        "         │            │",
        "    ┌────┴────┐       │",
        "    ▼         ▼       │",
        " [Pass]   [Retry]─────┘",
        "    │",
        "    ▼",
        "┌─────────────────┐",
        "│Meeting Summary  │",
        "└────────┬────────┘",
        "         │",
        "         ▼",
        "    [Complete]",
        ""
    ]
    
    return "\n".join(lines)
