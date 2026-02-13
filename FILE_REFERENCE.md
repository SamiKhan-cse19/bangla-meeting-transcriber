# Meeting Transcriber - Complete File Reference

## 📁 Directory Structure

```
meeting-transcriber/
├── 📄 README.md                    # Main documentation
├── 📄 GETTING_STARTED.md           # Quick start guide
├── 📄 WORKFLOW.md                  # Architecture details
├── 📄 FILE_REFERENCE.md            # This file
├── 📄 requirements.txt             # Python dependencies
├── 📄 setup.py                     # Package installation
├── 📄 Makefile                     # Common tasks
├── 📄 .env.example                 # Environment variables template
├── 📄 .gitignore                   # Git ignore rules
│
├── config/                         # Configuration files (YAML)
│   ├── diarization.yaml           # Diarization settings
│   ├── transcription.yaml         # Transcription settings
│   ├── llm.yaml                   # LLM settings
│   └── logging.yaml               # Logging configuration
│
├── agents/                         # LangGraph agent implementations
│   ├── __init__.py
│   ├── diarization_agent.py       # Speaker diarization
│   ├── segmentation_agent.py      # Audio segmentation
│   ├── transcription_agent.py     # Speech-to-text
│   ├── speaker_summary_agent.py   # Per-speaker summaries
│   ├── meeting_summary_agent.py   # Overall summary
│   └── quality_control_agent.py   # Quality validation
│
├── models/                         # Model wrapper implementations
│   ├── __init__.py
│   ├── diarization/
│   │   ├── __init__.py
│   │   └── pyannote_wrapper.py    # Pyannote.audio wrapper
│   ├── transcription/
│   │   ├── __init__.py
│   │   └── whisper_wrapper.py     # Whisper model wrapper
│   └── llm/
│       ├── __init__.py
│       └── ollama_client.py       # Ollama API client
│
├── graph/                          # LangGraph workflow
│   ├── __init__.py
│   ├── state.py                   # State definition
│   ├── workflow.py                # Main workflow orchestration
│   ├── nodes.py                   # Node functions
│   └── edges.py                   # Edge/routing functions
│
├── pipelines/                      # Execution scripts
│   ├── run_meeting_transcriber.py # Main CLI script
│   ├── quick_start.py             # Quick demo script
│   ├── complete_example.py        # Full example with all features
│   └── batch_transcribe.py        # Batch processing script
│
├── utils/                          # Utility functions
│   ├── __init__.py
│   ├── audio.py                   # Audio processing utilities
│   ├── text.py                    # Text processing utilities
│   ├── time.py                    # Time/duration utilities
│   ├── io.py                      # File I/O utilities
│   ├── visualization.py           # Visualization utilities
│   └── batch.py                   # Batch processing utilities
│
└── tests/                          # Unit tests
    ├── __init__.py
    ├── helpers.py                  # Test helpers and fixtures
    ├── test_diarization.py         # Diarization tests
    ├── test_transcription.py       # Transcription tests
    └── test_workflow.py            # Workflow tests
```

## 📝 Python File Details

### Core Agent Files

#### `agents/diarization_agent.py`
**Purpose:** Identifies speakers in audio recordings  
**Key Classes:** `DiarizationAgent`  
**Dependencies:** pyannote.audio, graph.state  
**Key Methods:**
- `run(state)` - Execute diarization
- Uses pyannote.audio for speaker detection
- Implements caching for efficiency

#### `agents/segmentation_agent.py`
**Purpose:** Processes audio into speaker-based segments  
**Key Classes:** `SegmentationAgent`  
**Key Methods:**
- `run(state)` - Process diarization into segments
- `_merge_short_segments()` - Merge tiny segments
- `_split_long_segments()` - Split segments exceeding max duration
- `_normalize_speaker_labels()` - Normalize speaker IDs
- `_export_segments()` - Export audio segments to files

#### `agents/transcription_agent.py`
**Purpose:** Converts speech to text  
**Key Classes:** `TranscriptionAgent`  
**Key Methods:**
- `run(state)` - Execute transcription
- `_should_use_whisper()` - Model selection logic
- `_organize_by_speaker()` - Organize transcripts by speaker
- Implements intelligent model selection based on audio quality

#### `agents/speaker_summary_agent.py`
**Purpose:** Generates per-speaker summaries using LLM  
**Key Classes:** `SpeakerSummaryAgent`  
**Dependencies:** Ollama, Gemma model  
**Key Methods:**
- `run(state)` - Generate speaker summaries
- Uses LLM to extract key points and action items

#### `agents/meeting_summary_agent.py`
**Purpose:** Creates overall meeting summary  
**Key Classes:** `MeetingSummaryAgent`  
**Dependencies:** Ollama, Gemma model  
**Key Methods:**
- `run(state)` - Generate meeting summary
- Synthesizes all speaker summaries into executive summary

#### `agents/quality_control_agent.py`
**Purpose:** Validates results and triggers retries  
**Key Classes:** `QualityControlAgent`  
**Key Methods:**
- `run(state)` - Perform quality checks
- `_generate_report()` - Create QC report
- Checks for empty transcripts, speaker imbalance, etc.

### Model Wrapper Files

#### `models/diarization/pyannote_wrapper.py`
**Purpose:** Wrapper for pyannote.audio speaker diarization  
**Key Classes:** `PyannoteWrapper`  
**Key Methods:**
- `diarize()` - Perform speaker diarization
- `get_speaker_statistics()` - Calculate speaker stats
- `merge_short_segments()` - Merge short segments

#### `models/transcription/whisper_wrapper.py`
**Purpose:** Wrapper for Whisper speech recognition  
**Key Classes:** `WhisperWrapper`  
**Supports:** openai-whisper and faster-whisper  
**Key Methods:**
- `transcribe()` - Transcribe audio file
- `transcribe_segment()` - Transcribe specific segment
- `batch_transcribe()` - Batch transcription

#### `models/llm/ollama_client.py`
**Purpose:** Client for Ollama API (local LLM inference)  
**Key Classes:** `OllamaClient`  
**Key Methods:**
- `generate()` - Generate text completion
- `chat()` - Chat completion with history
- `summarize_speaker()` - Summarize speaker contributions
- `summarize_meeting()` - Generate meeting summary

### Graph/Workflow Files

#### `graph/state.py`
**Purpose:** Defines the central state object  
**Key Classes:** `MeetingState`, `DiarizationSegment`, `TranscriptSegment`, `SpeakerSummary`  
**Key Attributes:**
- Audio path and meeting ID
- Diarization, segments, transcripts
- Speaker and meeting summaries
- Errors, warnings, metadata
- Cache management

#### `graph/workflow.py`
**Purpose:** Main LangGraph workflow orchestration  
**Key Classes:** `MeetingTranscriptionWorkflow`  
**Key Methods:**
- `_build_graph()` - Construct the workflow graph
- `_should_retry()` - Conditional routing logic
- `run()` - Execute the workflow
- `visualize()` - Generate workflow visualization

#### `graph/nodes.py`
**Purpose:** Node wrapper functions for LangGraph  
**Key Classes:** `GraphNodes`  
**Methods:** Wrapper methods for each agent (diarize, segment, transcribe, etc.)

#### `graph/edges.py`
**Purpose:** Edge/routing functions for conditional flow  
**Key Functions:**
- `should_retry_transcription()` - QC routing
- `check_diarization_success()` - Diarization validation
- `check_transcription_quality()` - Transcription routing
- `check_speaker_count()` - Speaker-based routing

### Pipeline/Execution Files

#### `pipelines/run_meeting_transcriber.py`
**Purpose:** Main CLI for running the transcriber  
**Usage:** `python run_meeting_transcriber.py audio.mp3`  
**Features:**
- Command-line argument parsing
- Configuration loading
- Results saving
- Progress reporting

#### `pipelines/quick_start.py`
**Purpose:** Quick demo/testing script  
**Features:**
- Minimal configuration
- Quick testing with tiny models
- Example usage patterns

#### `pipelines/complete_example.py`
**Purpose:** Complete demonstration of all features  
**Features:**
- Step-by-step workflow execution
- Detailed output generation
- Visualization of results
- All features demonstrated

#### `pipelines/batch_transcribe.py`
**Purpose:** Batch processing of multiple meetings  
**Usage:** `python batch_transcribe.py --directory data/raw_audio`  
**Features:**
- Parallel processing support
- Batch statistics
- Summary reports

### Utility Files

#### `utils/audio.py`
**Purpose:** Audio processing utilities  
**Key Functions:**
- `get_audio_duration()` - Get audio file duration
- `estimate_audio_quality()` - Estimate audio quality
- `convert_to_wav()` - Convert audio formats

#### `utils/text.py`
**Purpose:** Text processing utilities  
**Key Functions:**
- `clean_transcript_text()` - Clean transcripts
- `extract_action_items()` - Find action items
- `split_into_sentences()` - Sentence splitting
- `extract_keywords()` - Keyword extraction
- `format_timestamp()` - Format time strings

#### `utils/time.py`
**Purpose:** Time and duration utilities  
**Key Functions:**
- `seconds_to_hms()` - Convert seconds to HH:MM:SS
- `format_duration()` - Human-readable durations
- `parse_timestamp()` - Parse timestamp strings
- `calculate_overlap()` - Calculate time overlap

#### `utils/io.py`
**Purpose:** File I/O utilities  
**Key Functions:**
- `load_json()`, `save_json()` - JSON operations
- `load_yaml()`, `save_yaml()` - YAML operations
- `load_pickle()`, `save_pickle()` - Pickle operations
- `ensure_directory()` - Directory management
- `safe_filename()` - Sanitize filenames

#### `utils/visualization.py`
**Purpose:** Visualization and reporting utilities  
**Key Functions:**
- `generate_workflow_report()` - Create text reports
- `export_statistics_json()` - Export stats
- `create_speaker_timeline_text()` - ASCII timeline
- `format_speaker_statistics()` - Format stats
- `visualize_workflow_dag()` - ASCII workflow diagram

#### `utils/batch.py`
**Purpose:** Batch processing utilities  
**Key Classes:** `BatchProcessor`  
**Key Methods:**
- `process_single()` - Process one meeting
- `process_batch()` - Process multiple meetings
- `process_directory()` - Process directory of files

### Test Files

#### `tests/helpers.py`
**Purpose:** Test helpers and fixtures  
**Key Functions:**
- `create_test_audio_file()` - Generate test audio
- `create_mock_diarization()` - Mock diarization data
- `create_mock_transcripts()` - Mock transcripts
- `create_test_meeting_state()` - Mock state object
- `MockLLMClient`, `MockWhisperModel` - Mock models

#### `tests/test_diarization.py`
**Purpose:** Unit tests for diarization agent  
**Tests:** Initialization, caching, error handling

#### `tests/test_transcription.py`
**Purpose:** Unit tests for transcription agent  
**Tests:** Model selection, caching, error handling

#### `tests/test_workflow.py`
**Purpose:** Unit tests for LangGraph workflow  
**Tests:** Workflow creation, state management, routing logic

## 🔧 Configuration Files

### `config/diarization.yaml`
Pyannote configuration (model, device, caching)

### `config/transcription.yaml`
Whisper configuration (model size, device, implementation)

### `config/llm.yaml`
Ollama/Gemma configuration (model, temperature, prompts)

### `config/logging.yaml`
Logging setup (handlers, formatters, levels)

## 📦 Package Files

### `setup.py`
Package installation configuration for pip install

### `requirements.txt`
Python dependencies for pip

### `Makefile`
Common commands (install, test, clean, run)

## 🎯 Entry Points

1. **Single Meeting:** `python pipelines/run_meeting_transcriber.py audio.mp3`
2. **Quick Demo:** `python pipelines/quick_start.py`
3. **Full Example:** `python pipelines/complete_example.py audio.mp3`
4. **Batch Processing:** `python pipelines/batch_transcribe.py --directory data/`

## 📊 Data Flow

```
Audio File
    ↓
DiarizationAgent (pyannote_wrapper.py)
    ↓
SegmentationAgent
    ↓
TranscriptionAgent (whisper_wrapper.py)
    ↓
SpeakerSummaryAgent (ollama_client.py)
    ↓
QualityControlAgent → [retry if needed]
    ↓
MeetingSummaryAgent (ollama_client.py)
    ↓
Final Output (JSON + Markdown)
```

## 🧪 Testing

Run all tests:
```bash
pytest tests/
```

Run specific test file:
```bash
pytest tests/test_workflow.py -v
```

Run with coverage:
```bash
pytest tests/ --cov=. --cov-report=html
```

## 📚 Import Structure

```python
# Main workflow
from graph.workflow import create_workflow
from graph.state import MeetingState

# Individual agents
from agents.diarization_agent import DiarizationAgent
from agents.transcription_agent import TranscriptionAgent

# Model wrappers
from models.diarization.pyannote_wrapper import PyannoteWrapper
from models.transcription.whisper_wrapper import WhisperWrapper
from models.llm.ollama_client import OllamaClient

# Utilities
from utils.audio import get_audio_duration
from utils.text import clean_transcript_text
from utils.io import load_json, save_json
from utils.batch import BatchProcessor
```

## 🔍 Quick Reference

**Need to:** → **Use file:**
- Run one meeting → `pipelines/run_meeting_transcriber.py`
- Process multiple meetings → `pipelines/batch_transcribe.py`
- Test the system → `pipelines/quick_start.py`
- Understand architecture → `WORKFLOW.md`
- Get started quickly → `GETTING_STARTED.md`
- Configure models → `config/*.yaml`
- Write tests → `tests/helpers.py`
- Add utilities → `utils/`
- Modify workflow → `graph/workflow.py`
- Change agents → `agents/*.py`

---

**Total Python Files:** 30+  
**Lines of Code:** ~8,000+  
**Test Coverage:** Core components covered  
**Documentation:** Comprehensive
