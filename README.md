# Meeting Transcriber

An agentic workflow for meeting transcription and summarization using LangGraph, Whisper, and local LLMs.

## 🏗️ Architecture

This project implements a multi-agent pipeline for processing meeting recordings:

```
Audio → Diarization → Segmentation → Transcription
     → Speaker Summaries → Global Summary → Quality Control
```

### Key Components

- **Diarization Agent**: Identifies speakers using pyannote.audio
- **Segmentation Agent**: Processes audio into manageable chunks
- **Transcription Agent**: Converts speech to text using Whisper
- **Speaker Summary Agent**: Summarizes each speaker's contributions (Gemma via Ollama)
- **Meeting Summary Agent**: Creates executive summary (Gemma via Ollama)
- **Quality Control Agent**: Validates results and triggers retries if needed

## 📁 Project Structure

```
meeting-transcriber/
├── config/              # Configuration files (YAML)
├── data/                # Data directories
│   ├── raw_audio/      # Input audio files
│   ├── segments/       # Audio segments by speaker
│   ├── transcripts/    # Transcription outputs
│   ├── summaries/      # Final summaries
│   └── cache/          # Cached intermediate results
├── models/              # Model wrappers
│   ├── diarization/    # Pyannote wrapper
│   ├── transcription/  # Whisper wrapper
│   └── llm/            # Ollama client
├── agents/              # LangGraph agents
├── graph/               # LangGraph workflow definition
├── pipelines/           # Main execution scripts
├── utils/               # Utility functions
└── tests/               # Unit tests
```

## 🚀 Installation

### Prerequisites

1. **Python 3.9+**
2. **Ollama** (for local LLM inference)
3. **FFmpeg** (for audio processing)
4. **Hugging Face Account** (for pyannote.audio)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Set up Ollama

Install Ollama from https://ollama.ai

Pull the Gemma model:
```bash
ollama pull gemma2:9b
```

Verify it's running:
```bash
ollama list
```

### Step 3: Set up Pyannote.audio

1. Create a Hugging Face account: https://huggingface.co
2. Accept the pyannote terms: https://huggingface.co/pyannote/speaker-diarization-3.1
3. Get your access token: https://huggingface.co/settings/tokens
4. Set the environment variable:

```bash
export HF_AUTH_TOKEN="your_token_here"
```

Or add it to your `.env` file:
```
HF_AUTH_TOKEN=your_token_here
```

## 📋 Usage

### Basic Usage

```bash
python pipelines/run_meeting_transcriber.py path/to/meeting.mp3
```

### With Options

```bash
python pipelines/run_meeting_transcriber.py \
    path/to/meeting.mp3 \
    --output-dir data/summaries \
    --meeting-context "Q4 Planning Meeting" \
    --cache-dir data/cache
```

### Output Files

The pipeline generates:
- `meeting_summary.md` - Markdown summary with decisions, action items, etc.
- `full_transcript.txt` - Complete timestamped transcript
- `results.json` - Structured JSON output with all data

## ⚙️ Configuration

### Diarization (`config/diarization.yaml`)

```yaml
model:
  name: "pyannote/speaker-diarization-3.1"
  device: "cpu"  # or "cuda"

settings:
  min_speakers: null  # auto-detect
  max_speakers: null
```

### Transcription (`config/transcription.yaml`)

```yaml
whisper:
  model_size: "base"  # tiny, base, small, medium, large
  implementation: "faster"  # faster-whisper is recommended
  device: "cpu"
```

### LLM (`config/llm.yaml`)

```yaml
ollama:
  base_url: "http://localhost:11434"
  model: "gemma2:9b"
  
summarization:
  temperature: 0.3  # Lower = more focused summaries
```

## 🎯 Features

### ✅ Deterministic Audio Processing
- Reliable speaker diarization with pyannote
- High-quality transcription with Whisper
- Caching to avoid redundant processing

### ✅ LLM-Powered Summarization
- Per-speaker summaries with key points and action items
- Executive meeting summary with decisions and next steps
- Structured JSON output for easy integration

### ✅ Intelligent Quality Control
- Validates transcript quality
- Detects speaker imbalances
- Automatic retry logic for failed segments

### ✅ Caching Strategy
- Diarization results cached
- Transcriptions cached per segment
- Speaker summaries cached
- Fast retries without reprocessing

## 🔧 Advanced Usage

### Custom Workflow

```python
from graph.state import MeetingState
from graph.workflow import create_workflow

# Load config
config = {...}

# Create workflow
workflow = create_workflow(config)

# Create initial state
state = MeetingState(
    audio_path="meeting.mp3",
    cache_dir="data/cache"
)

# Run workflow
final_state = workflow.run(state)

# Access results
print(final_state.meeting_summary)
print(final_state.action_items)
```

### Visualize Workflow

```python
workflow.visualize("workflow_graph.png")
```

## 🧪 Testing

Run tests:
```bash
pytest tests/
```

With coverage:
```bash
pytest tests/ --cov=. --cov-report=html
```

## 📊 Model Selection

### Transcription Models

| Model | Use Case | Speed | Quality |
|-------|----------|-------|---------|
| Whisper Tiny | Quick tests | Very Fast | Basic |
| Whisper Base | Standard | Fast | Good |
| Whisper Small | Better quality | Medium | Very Good |
| Whisper Medium | High quality | Slow | Excellent |

### Summarization Models

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| Gemma 2B | 2B | Fast | Good |
| Gemma2 9B | 9B | Medium | Excellent |
| Gemma2 27B | 27B | Slow | Outstanding |

## 🐛 Troubleshooting

### "Cannot connect to Ollama"
- Make sure Ollama is running: `ollama serve`
- Check the URL in `config/llm.yaml`

### "Pyannote authentication failed"
- Set your HF token: `export HF_AUTH_TOKEN="your_token"`
- Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1

### "CUDA out of memory"
- Switch to CPU in config files
- Use smaller models
- Process shorter audio segments

### "Empty transcripts"
- Check audio quality
- Try a larger Whisper model
- Verify audio format is supported

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- [pyannote.audio](https://github.com/pyannote/pyannote-audio) - Speaker diarization
- [Whisper](https://github.com/openai/whisper) - Speech recognition
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agentic workflows
- [Ollama](https://ollama.ai) - Local LLM inference
- [Gemma](https://ai.google.dev/gemma) - LLM by Google

## 📚 Documentation

For more details, see:
- [Architecture Guide](docs/architecture.md) (to be created)
- [API Reference](docs/api.md) (to be created)
- [Configuration Guide](docs/configuration.md) (to be created)

## 🗺️ Roadmap

- [ ] Support for Gemma ASR as alternative to Whisper
- [ ] Real-time streaming transcription
- [ ] Multi-language support
- [ ] Speaker identification (beyond labels)
- [ ] Integration with calendar systems
- [ ] Web UI for easier usage
- [ ] Docker deployment
- [ ] Cloud deployment guides

---

**Built with ❤️ using LangGraph and local-first AI**
