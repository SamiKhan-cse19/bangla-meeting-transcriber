# API Reference

Complete API reference for the Meeting Transcriber library.

## Table of Contents

- [Core Classes](#core-classes)
  - [MeetingState](#meetingstate)
  - [MeetingTranscriptionWorkflow](#meetingtranscriptionworkflow)
- [Agents](#agents)
  - [DiarizationAgent](#diarizationagent)
  - [SegmentationAgent](#segmentationagent)
  - [TranscriptionAgent](#transcriptionagent)
  - [SpeakerSummaryAgent](#speakersummaryagent)
  - [MeetingSummaryAgent](#meetingsummaryagent)
  - [QualityControlAgent](#qualitycontrolagent)
- [Model Wrappers](#model-wrappers)
  - [PyannoteWrapper](#pyannotewrapper)
  - [WhisperWrapper](#whisperwrapper)
  - [OllamaClient](#ollamaclient)
- [Utilities](#utilities)

---

## Core Classes

### MeetingState

Central state object passed through all agents in the workflow.

**Location:** `graph/state.py`

#### Initialization

```python
from graph.state import MeetingState

state = MeetingState(
    audio_path: str,
    meeting_id: Optional[str] = None,
    cache_dir: Optional[str] = None
)
```

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `audio_path` | `str` | Path to input audio file |
| `meeting_id` | `str` | Unique meeting identifier |
| `diarization` | `List[DiarizationSegment]` | Speaker segments |
| `segments` | `List[Dict]` | Processed audio segments |
| `transcripts` | `List[TranscriptSegment]` | Transcribed text |
| `transcripts_by_speaker` | `Dict[str, List]` | Transcripts grouped by speaker |
| `speaker_summaries` | `List[SpeakerSummary]` | Per-speaker summaries |
| `meeting_summary` | `str` | Full meeting summary |
| `executive_summary` | `str` | Executive summary |
| `decisions` | `List[str]` | Key decisions |
| `action_items` | `List[str]` | Action items |
| `errors` | `List[str]` | Error messages |
| `warnings` | `List[str]` | Warning messages |
| `metadata` | `Dict` | Additional metadata |

#### Methods

**add_error(error: str)**
```python
state.add_error("Transcription failed for segment 5")
```

**add_warning(warning: str)**
```python
state.add_warning("Low confidence on segment 3")
```

**should_retry() -> bool**
```python
if state.should_retry():
    # Retry logic
```

**mark_complete()**
```python
state.mark_complete()  # Marks processing end time
```

**get_processing_duration() -> float**
```python
duration = state.get_processing_duration()  # Returns seconds
```

**to_dict() -> Dict**
```python
state_dict = state.to_dict()  # For serialization
```

---

### MeetingTranscriptionWorkflow

LangGraph workflow that orchestrates all agents.

**Location:** `graph/workflow.py`

#### Initialization

```python
from graph.workflow import create_workflow

config = {
    "diarization": {...},
    "segmentation": {...},
    "transcription": {...},
    "speaker_summary": {...},
    "meeting_summary": {...},
    "quality_control": {...}
}

workflow = create_workflow(config)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Execute the complete workflow.

```python
initial_state = MeetingState(audio_path="meeting.mp3")
final_state = workflow.run(initial_state)
```

**visualize(output_path: str)**

Generate workflow diagram.

```python
workflow.visualize("workflow_graph.png")
```

---

## Agents

### DiarizationAgent

Performs speaker diarization using pyannote.audio.

**Location:** `agents/diarization_agent.py`

#### Initialization

```python
from agents.diarization_agent import DiarizationAgent

agent = DiarizationAgent(
    model_name: str = "pyannote/speaker-diarization-3.1",
    auth_token: str = None,
    device: str = None,
    use_cache: bool = True
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Execute diarization on audio file.

```python
state = agent.run(state)
```

**Outputs:**
- `state.diarization`: List of speaker segments
- `state.metadata["total_speakers"]`: Number of speakers
- `state.metadata["speaker_stats"]`: Statistics per speaker

---

### SegmentationAgent

Processes diarization output into audio segments.

**Location:** `agents/segmentation_agent.py`

#### Initialization

```python
from agents.segmentation_agent import SegmentationAgent

agent = SegmentationAgent(
    min_segment_duration: float = 1.0,
    max_segment_duration: float = 30.0,
    merge_gap_threshold: float = 0.5,
    output_dir: str = "data/segments"
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Process and export audio segments.

```python
state = agent.run(state)
```

**Outputs:**
- `state.segments`: List of segment definitions
- `state.segment_audio_paths`: Paths to exported audio files

---

### TranscriptionAgent

Transcribes audio segments to text.

**Location:** `agents/transcription_agent.py`

#### Initialization

```python
from agents.transcription_agent import TranscriptionAgent

agent = TranscriptionAgent(
    whisper_model: str = "base",
    whisper_implementation: str = "faster",
    device: str = "cpu",
    quality_threshold: float = 0.6,
    use_cache: bool = True
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Transcribe all segments.

```python
state = agent.run(state)
```

**Outputs:**
- `state.transcripts`: List of transcribed segments
- `state.transcripts_by_speaker`: Transcripts organized by speaker

---

### SpeakerSummaryAgent

Generates summaries for each speaker using LLM.

**Location:** `agents/speaker_summary_agent.py`

#### Initialization

```python
from agents.speaker_summary_agent import SpeakerSummaryAgent

agent = SpeakerSummaryAgent(
    ollama_url: str = "http://localhost:11434",
    model: str = "gemma2:9b",
    temperature: float = 0.3
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Generate summaries for all speakers.

```python
state = agent.run(state)
```

**Outputs:**
- `state.speaker_summaries`: List of SpeakerSummary objects

---

### MeetingSummaryAgent

Generates overall meeting summary using LLM.

**Location:** `agents/meeting_summary_agent.py`

#### Initialization

```python
from agents.meeting_summary_agent import MeetingSummaryAgent

agent = MeetingSummaryAgent(
    ollama_url: str = "http://localhost:11434",
    model: str = "gemma2:9b",
    temperature: float = 0.3
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Generate overall meeting summary.

```python
state = agent.run(state)
```

**Outputs:**
- `state.meeting_summary`: Full markdown summary
- `state.executive_summary`: Brief overview
- `state.decisions`: List of key decisions
- `state.action_items`: List of action items
- `state.open_questions`: List of open questions

---

### QualityControlAgent

Validates results and triggers retries.

**Location:** `agents/quality_control_agent.py`

#### Initialization

```python
from agents.quality_control_agent import QualityControlAgent

agent = QualityControlAgent(
    min_transcript_length: int = 10,
    min_summary_length: int = 50,
    max_speaker_imbalance_ratio: float = 10.0,
    empty_transcript_threshold: float = 0.3
)
```

#### Methods

**run(state: MeetingState) -> MeetingState**

Perform quality control checks.

```python
state = agent.run(state)
```

**Outputs:**
- `state.metadata["qc_report"]`: Quality control report

---

## Model Wrappers

### PyannoteWrapper

Wrapper for pyannote.audio speaker diarization.

**Location:** `models/diarization/pyannote_wrapper.py`

#### Initialization

```python
from models.diarization.pyannote_wrapper import PyannoteWrapper

diarizer = PyannoteWrapper(
    model_name: str = "pyannote/speaker-diarization-3.1",
    use_auth_token: str = None,
    device: str = None
)
```

#### Methods

**diarize(audio_path: str, ...) -> List[Dict]**

```python
segments = diarizer.diarize(
    audio_path="meeting.mp3",
    min_speakers=None,
    max_speakers=None
)
```

**get_speaker_statistics(segments: List[Dict]) -> Dict**

```python
stats = diarizer.get_speaker_statistics(segments)
```

---

### WhisperWrapper

Wrapper for Whisper speech recognition.

**Location:** `models/transcription/whisper_wrapper.py`

#### Initialization

```python
from models.transcription.whisper_wrapper import WhisperWrapper

whisper = WhisperWrapper(
    model_size: str = "base",
    implementation: str = "faster",
    device: str = "cpu",
    compute_type: str = "int8"
)
```

#### Methods

**transcribe(audio_path: str, ...) -> Dict**

```python
result = whisper.transcribe(
    audio_path="segment.wav",
    language=None,
    word_timestamps=False
)
```

**transcribe_segment(audio_path: str, start: float, end: float) -> str**

```python
text = whisper.transcribe_segment(
    audio_path="meeting.mp3",
    start=10.0,
    end=25.5
)
```

---

### OllamaClient

Client for local LLM inference via Ollama.

**Location:** `models/llm/ollama_client.py`

#### Initialization

```python
from models.llm.ollama_client import OllamaClient

client = OllamaClient(
    base_url: str = "http://localhost:11434",
    model: str = "gemma2:9b",
    timeout: int = 300
)
```

#### Methods

**generate(prompt: str, ...) -> str**

```python
response = client.generate(
    prompt="Summarize this meeting.",
    system="You are a meeting analyst.",
    temperature=0.3
)
```

**summarize_speaker(speaker: str, utterances: List[str]) -> Dict**

```python
summary = client.summarize_speaker(
    speaker="Speaker_1",
    utterances=["I think we should...", "Let me add..."]
)
```

**summarize_meeting(speaker_summaries: List[Dict]) -> Dict**

```python
summary = client.summarize_meeting(
    speaker_summaries=[...]
)
```

---

## Utilities

### Audio Utilities

**Location:** `utils/audio.py`

```python
from utils.audio import (
    get_audio_duration,
    estimate_audio_quality,
    convert_to_wav
)

duration = get_audio_duration("meeting.mp3")
quality = estimate_audio_quality("meeting.mp3")
wav_path = convert_to_wav("meeting.mp3", sample_rate=16000)
```

### Text Utilities

**Location:** `utils/text.py`

```python
from utils.text import (
    clean_transcript_text,
    extract_action_items,
    extract_keywords,
    split_into_sentences
)

clean = clean_transcript_text(raw_text)
actions = extract_action_items(text)
keywords = extract_keywords(text, top_n=10)
sentences = split_into_sentences(text)
```

### Time Utilities

**Location:** `utils/time.py`

```python
from utils.time import (
    format_duration,
    format_timestamp,
    get_time_range_label
)

duration_str = format_duration(3665)  # "1h 1m 5s"
timestamp_str = format_timestamp(123.5)  # "02:03"
range_str = get_time_range_label(10.0, 25.5)  # "[00:10 - 00:25]"
```

### I/O Utilities

**Location:** `utils/io.py`

```python
from utils.io import (
    load_json,
    save_json,
    load_yaml,
    save_yaml,
    ensure_directory
)

data = load_json("config.json")
save_json(data, "output.json")

config = load_yaml("config.yaml")
ensure_directory("output/summaries")
```

---

## Configuration Reference

### Complete Configuration Example

```yaml
# config/complete_example.yaml

diarization:
  model:
    name: "pyannote/speaker-diarization-3.1"
    auth_token: ${HF_AUTH_TOKEN}
    device: "cpu"
  settings:
    min_speakers: null
    max_speakers: null
  cache:
    enabled: true
    directory: "data/cache"

transcription:
  whisper:
    model_size: "base"
    implementation: "faster"
    device: "cpu"
    compute_type: "int8"
  settings:
    language: null
    quality_threshold: 0.6
  cache:
    enabled: true

llm:
  ollama:
    base_url: "http://localhost:11434"
    model: "gemma2:9b"
    timeout: 300
  summarization:
    temperature: 0.3

quality_control:
  min_transcript_length: 10
  min_summary_length: 50
  max_speaker_imbalance_ratio: 10.0
  empty_transcript_threshold: 0.3
```

---

## Error Handling

All agents follow this error handling pattern:

```python
try:
    # Agent logic
    result = process()
    return updated_state
except Exception as e:
    logger.error(f"Agent failed: {e}")
    state.add_error(f"Agent failed: {str(e)}")
    return state
```

Errors are collected in `state.errors` but don't stop the workflow.

---

## Type Hints

The codebase uses Python type hints:

```python
from typing import List, Dict, Optional

def process_segments(
    segments: List[Dict],
    config: Optional[Dict] = None
) -> List[Dict]:
    ...
```

---

## Logging

Configure logging via `config/logging.yaml` or programmatically:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
logger.info("Processing started")
```

---

For more examples, see:
- `pipelines/demo.py` - Feature demonstration
- `pipelines/quick_start.py` - Simple example
- `tests/` - Unit tests with examples
