"""
Quality Control Agent - Validates results and triggers retries if needed.
This is where agentic workflows shine.
"""
import logging
from graph.state import MeetingState

logger = logging.getLogger(__name__)


class QualityControlAgent:
    """Agent responsible for quality control and validation."""
    
    def __init__(
        self,
        min_transcript_length: int = 10,
        min_summary_length: int = 50,
        max_speaker_imbalance_ratio: float = 10.0,
        empty_transcript_threshold: float = 0.3
    ):
        """
        Initialize the quality control agent.
        
        Args:
            min_transcript_length: Minimum length for a valid transcript
            min_summary_length: Minimum length for a valid summary
            max_speaker_imbalance_ratio: Maximum ratio between most/least active speakers
            empty_transcript_threshold: Maximum ratio of empty transcripts allowed
        """
        self.min_transcript_length = min_transcript_length
        self.min_summary_length = min_summary_length
        self.max_speaker_imbalance_ratio = max_speaker_imbalance_ratio
        self.empty_transcript_threshold = empty_transcript_threshold
        
        logger.info("Quality control agent initialized")
    
    def run(self, state: MeetingState) -> MeetingState:
        """
        Perform quality control checks.
        
        Args:
            state: Current meeting state
            
        Returns:
            Updated meeting state with QC results
        """
        logger.info("Starting quality control checks")
        
        issues_found = []
        
        # Check 1: Empty or failed transcripts
        if state.transcripts:
            empty_count = sum(
                1 for t in state.transcripts
                if not t.text or t.text == "[TRANSCRIPTION FAILED]" or len(t.text) < self.min_transcript_length
            )
            empty_ratio = empty_count / len(state.transcripts)
            
            if empty_ratio > self.empty_transcript_threshold:
                issue = f"Too many empty transcripts: {empty_count}/{len(state.transcripts)} ({empty_ratio:.1%})"
                issues_found.append(issue)
                logger.warning(issue)
        
        # Check 2: Extremely short summaries
        if state.speaker_summaries:
            for speaker_summary in state.speaker_summaries:
                if len(speaker_summary.summary) < self.min_summary_length:
                    issue = f"{speaker_summary.speaker} summary too short: {len(speaker_summary.summary)} chars"
                    issues_found.append(issue)
                    logger.warning(issue)
        
        # Check 3: Speaker imbalance
        if state.speaker_summaries and len(state.speaker_summaries) > 1:
            durations = [s.total_duration for s in state.speaker_summaries]
            max_duration = max(durations)
            min_duration = min(durations)
            
            if min_duration > 0:
                imbalance_ratio = max_duration / min_duration
                if imbalance_ratio > self.max_speaker_imbalance_ratio:
                    issue = f"Severe speaker imbalance: {imbalance_ratio:.1f}x ratio"
                    issues_found.append(issue)
                    logger.warning(issue)
        
        # Check 4: Missing expected components
        if not state.diarization:
            issues_found.append("No diarization results")
        
        if not state.segments:
            issues_found.append("No segments created")
        
        if not state.transcripts:
            issues_found.append("No transcripts generated")
        
        if not state.speaker_summaries:
            issues_found.append("No speaker summaries")
        
        if not state.meeting_summary:
            issues_found.append("No meeting summary")
        
        # Determine if we should retry
        if issues_found:
            # Check if we've already retried too many times
            if state.should_retry():
                logger.warning(f"Quality issues found, will retry (attempt {state.retry_count + 1}/{state.max_retries})")
                for issue in issues_found:
                    state.add_warning(f"QC: {issue}")
                
                # Decide what to retry based on issues
                if any("transcript" in issue.lower() for issue in issues_found):
                    logger.info("QC suggests re-transcription")
                    # Clear transcripts to trigger retry
                    # In a more sophisticated system, we might adjust parameters
                    state.retry_count += 1
                else:
                    # Other issues - log but continue
                    logger.info("QC issues noted but continuing")
                    for issue in issues_found:
                        state.add_warning(f"QC (non-critical): {issue}")
            else:
                logger.error(f"Max retries ({state.max_retries}) reached, proceeding with issues")
                for issue in issues_found:
                    state.add_error(f"QC (max retries): {issue}")
        else:
            logger.info("Quality control passed ✓")
        
        # Generate QC report
        qc_report = self._generate_report(state, issues_found)
        state.metadata["qc_report"] = qc_report
        
        return state
    
    def _generate_report(self, state: MeetingState, issues: list) -> dict:
        """
        Generate a quality control report.
        
        Args:
            state: Meeting state
            issues: List of issues found
            
        Returns:
            Dictionary with QC metrics
        """
        report = {
            "status": "PASSED" if not issues else "FAILED" if not state.should_retry() else "RETRY",
            "issues_found": len(issues),
            "issues": issues,
            "metrics": {}
        }
        
        # Add metrics
        if state.transcripts:
            valid_transcripts = [
                t for t in state.transcripts
                if t.text and t.text != "[TRANSCRIPTION FAILED]" and len(t.text) >= self.min_transcript_length
            ]
            report["metrics"]["transcript_success_rate"] = len(valid_transcripts) / len(state.transcripts)
        
        if state.speaker_summaries:
            report["metrics"]["speakers_summarized"] = len(state.speaker_summaries)
            report["metrics"]["total_action_items"] = sum(
                len(s.action_items) for s in state.speaker_summaries
            )
        
        if state.metadata.get("total_duration"):
            report["metrics"]["meeting_duration_seconds"] = state.metadata["total_duration"]
        
        report["metrics"]["processing_duration_seconds"] = state.get_processing_duration()
        
        return report
