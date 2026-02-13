# Meeting Transcriber Workflow

## High-Level Flow

```
┌─────────────────┐
│   Audio File    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Diarization    │  ← Deterministic (pyannote.audio)
│  Agent          │     - Identifies speakers
└────────┬────────┘     - Segments by speaker
         │
         ▼
┌─────────────────┐
│  Segmentation   │  ← Deterministic
│  Agent          │     - Merges short segments
└────────┬────────┘     - Splits long segments
         │              - Normalizes labels
         ▼
┌─────────────────┐
│  Transcription  │  ← Hybrid (can be agentic)
│  Agent          │     - Uses Whisper (or Gemma ASR)
└────────┬────────┘     - Decides model based on quality
         │
         ▼
┌─────────────────┐
│ Speaker Summary │  ← LLM-powered (Gemma via Ollama)
│  Agent          │     - Summarizes per speaker
└────────┬────────┘     - Extracts action items
         │              - Identifies key points
         ▼
┌─────────────────┐
│ Quality Control │  ← Validation + Retry Logic
│  Agent          │     - Checks transcript quality
└────────┬────────┘     - Validates summaries
         │              - Triggers retry if needed
         ▼
    ┌────┴────┐
    │         │
    ▼         ▼
┌───────┐  ┌──────────────────┐
│ Retry │  │ Meeting Summary  │  ← LLM-powered
│       │  │   Agent          │     - Executive summary
└───┬───┘  └────────┬─────────┘     - Consolidated actions
    │               │                - Final decisions
    │               ▼
    │         ┌──────────┐
    └────────►│   END    │
              └──────────┘
```

## Agent Details

### 1. Diarization Agent (Deterministic)

**Input:** Audio file  
**Output:** List of speaker segments with timestamps

```python
[
  {
    "speaker": "SPEAKER_01",
    "start": 0.0,
    "end": 12.5,
    "duration": 12.5
  },
  {
    "speaker": "SPEAKER_02", 
    "start": 12.7,
    "end": 25.3,
    "duration": 12.6
  }
]
```

**Characteristics:**
- Reproducible results
- Cached for efficiency
- No LLM involved

---

### 2. Segmentation Agent (Deterministic)

**Input:** Diarization segments + Audio file  
**Output:** Processed segments + Audio files

**Actions:**
1. Merge segments < 1.0s with adjacent same-speaker segments
2. Split segments > 30.0s into chunks
3. Normalize speaker labels (SPEAKER_01 → Speaker_1)
4. Export audio segments to files

---

### 3. Transcription Agent (Hybrid)

**Input:** Audio segments  
**Output:** Transcribed text with metadata

**Model Selection Logic:**
```python
if audio_quality < 0.6:
    use_whisper()  # More robust
else:
    use_gemma_asr()  # Faster (future)
```

**Output Format:**
```python
TranscriptSegment(
    speaker="Speaker_1",
    start=0.0,
    end=12.5,
    text="We need to finalize the Q4 roadmap...",
    confidence=0.89,
    model_used="whisper"
)
```

---

### 4. Speaker Summary Agent (LLM-Powered)

**Input:** Speaker's utterances  
**Output:** Structured summary

**Prompt Strategy:**
```
Summarize this speaker's contributions.
Focus on:
- Key decisions and opinions
- Action items
- Important questions
- Main points

Ignore fillers and pleasantries.
```

**Output:**
```json
{
  "summary": "Speaker_1 proposed the new feature...",
  "key_points": [
    "Emphasized mobile-first design",
    "Questioned the timeline feasibility"
  ],
  "action_items": [
    "Will review designs by Friday"
  ],
  "questions_raised": [
    "How will this affect the existing API?"
  ]
}
```

---

### 5. Quality Control Agent (Validation)

**Checks:**
1. ❌ Too many empty transcripts (> 30%)
2. ❌ Summaries too short (< 50 chars)
3. ❌ Severe speaker imbalance (10x+ ratio)
4. ❌ Missing expected components

**Decision Logic:**
```python
if issues_found and retry_count < max_retries:
    return "retry"  # Go back to transcription
elif issues_found and retry_count >= max_retries:
    return "fail"   # Proceed with errors
else:
    return "continue"  # All good!
```

---

### 6. Meeting Summary Agent (LLM-Powered)

**Input:** All speaker summaries  
**Output:** Executive summary

**Output Structure:**
```markdown
# Meeting Summary

## Executive Summary
[3-5 sentences overview]

## Key Decisions
- Decision 1
- Decision 2

## Action Items
- Action 1 (Owner)
- Action 2 (Owner)

## Open Questions
- Question 1
- Question 2

## Speaker Contributions
### Speaker_1
[Their summary]

### Speaker_2
[Their summary]
```

---

## State Object

The `MeetingState` object flows through all agents:

```python
@dataclass
class MeetingState:
    # Input
    audio_path: str
    meeting_id: str
    
    # Intermediate results
    diarization: List[DiarizationSegment]
    segments: List[Dict]
    transcripts: List[TranscriptSegment]
    transcripts_by_speaker: Dict[str, List]
    
    # Final outputs
    speaker_summaries: List[SpeakerSummary]
    meeting_summary: str
    executive_summary: str
    decisions: List[str]
    action_items: List[str]
    
    # Control flow
    errors: List[str]
    warnings: List[str]
    retry_count: int
    
    # Metadata
    metadata: Dict
    cache_paths: Dict
```

---

## Caching Strategy

```
Cache Layer 1: Diarization
    ↓
Cache Layer 2: Transcriptions (per segment)
    ↓
Cache Layer 3: Speaker Summaries
    ↓
Final Output: Meeting Summary
```

**Benefits:**
- Retries are cheap (no reprocessing)
- Experiments with different LLM prompts
- Resume interrupted processing

---

## Configuration Hierarchy

```
1. Default Config (config/*.yaml)
2. Environment Variables (.env)
3. Command-line Arguments
4. Runtime Overrides
```

---

## Example Usage

### Basic
```bash
python pipelines/run_meeting_transcriber.py meeting.mp3
```

### Advanced
```python
from graph.workflow import create_workflow
from graph.state import MeetingState

config = {...}
workflow = create_workflow(config)

state = MeetingState(
    audio_path="meeting.mp3",
    cache_dir="cache/"
)

result = workflow.run(state)
print(result.meeting_summary)
```

---

## Performance Characteristics

| Component | Time Complexity | Bottleneck |
|-----------|----------------|------------|
| Diarization | O(n) | CPU/GPU |
| Segmentation | O(n) | I/O |
| Transcription | O(n) | CPU/GPU |
| Summarization | O(k) | LLM latency |

Where:
- n = audio duration
- k = number of speakers

**Typical 30-minute meeting:**
- Diarization: 2-5 minutes
- Transcription: 5-10 minutes
- Summarization: 1-2 minutes
- **Total: ~10-15 minutes**

---

## Error Handling

Each agent has:
1. Try-catch blocks
2. Graceful degradation
3. Error logging to state
4. Continuation when possible

**Philosophy:** Better partial results than complete failure.
