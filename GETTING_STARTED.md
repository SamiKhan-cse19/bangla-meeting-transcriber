# 🚀 Getting Started with Meeting Transcriber

## Quick Setup (5 minutes)

### 1. Install Dependencies

```bash
cd meeting-transcriber
pip install -r requirements.txt
```

### 2. Set Up Ollama

```bash
# Install Ollama from https://ollama.ai
# Then pull the model:
ollama pull gemma2:9b

# Verify it's running:
ollama list
```

### 3. Get Hugging Face Token

1. Go to https://huggingface.co/settings/tokens
2. Create a new token
3. Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1
4. Set environment variable:

```bash
export HF_AUTH_TOKEN="your_token_here"
```

Or create a `.env` file:
```bash
cp .env.example .env
# Edit .env and add your token
```

### 4. Run Your First Transcription

```bash
# Place your audio file in data/raw_audio/
python pipelines/run_meeting_transcriber.py data/raw_audio/your_meeting.mp3
```

## 📁 Project Structure Overview

```
meeting-transcriber/
├── 📄 README.md          ← Start here!
├── 📄 WORKFLOW.md        ← Detailed architecture
├── 📄 GETTING_STARTED.md ← This file
│
├── config/               ← YAML configurations
│   ├── diarization.yaml
│   ├── transcription.yaml
│   ├── llm.yaml
│   └── logging.yaml
│
├── agents/               ← LangGraph agents
│   ├── diarization_agent.py
│   ├── segmentation_agent.py
│   ├── transcription_agent.py
│   ├── speaker_summary_agent.py
│   ├── meeting_summary_agent.py
│   └── quality_control_agent.py
│
├── models/               ← Model wrappers
│   ├── diarization/
│   │   └── pyannote_wrapper.py
│   ├── transcription/
│   │   └── whisper_wrapper.py
│   └── llm/
│       └── ollama_client.py
│
├── graph/                ← LangGraph workflow
│   ├── state.py         ← State definition
│   └── workflow.py      ← Graph orchestration
│
└── pipelines/            ← Execution scripts
    ├── run_meeting_transcriber.py  ← Main script
    └── quick_start.py              ← Example
```

## 🎯 Usage Examples

### Example 1: Basic Transcription

```bash
python pipelines/run_meeting_transcriber.py meeting.mp3
```

### Example 2: With Context

```bash
python pipelines/run_meeting_transcriber.py meeting.mp3 \
    --meeting-context "Q4 Planning Meeting" \
    --output-dir my_summaries
```

### Example 3: Custom Cache

```bash
python pipelines/run_meeting_transcriber.py meeting.mp3 \
    --cache-dir custom_cache \
    --output-dir outputs
```

### Example 4: Programmatic Usage

```python
from graph.state import MeetingState
from graph.workflow import create_workflow

# Minimal config
config = {
    "diarization": {
        "model_name": "pyannote/speaker-diarization-3.1",
        "device": "cpu"
    },
    "transcription": {
        "whisper_model": "base",
        "device": "cpu"
    },
    "speaker_summary": {
        "model": "gemma2:9b"
    },
    "meeting_summary": {
        "model": "gemma2:9b"
    }
}

# Create workflow
workflow = create_workflow(config)

# Create state
state = MeetingState(audio_path="meeting.mp3")

# Run
result = workflow.run(state)

# Access results
print(result.meeting_summary)
print(result.action_items)
```

## ⚙️ Configuration Tips

### Speed vs Quality

**Fast Processing (Testing):**
```yaml
# transcription.yaml
whisper:
  model_size: "tiny"  # Fastest
```

**Balanced (Production):**
```yaml
whisper:
  model_size: "base"  # Good balance
```

**High Quality:**
```yaml
whisper:
  model_size: "medium"  # Best quality
```

### GPU Acceleration

If you have a CUDA-capable GPU:

```yaml
# diarization.yaml
model:
  device: "cuda"

# transcription.yaml  
whisper:
  device: "cuda"
```

### Different LLM Models

```yaml
# llm.yaml
ollama:
  model: "gemma2:2b"   # Faster, less accurate
  # or
  model: "gemma2:9b"   # Balanced (recommended)
  # or
  model: "gemma2:27b"  # Slower, more accurate
```

## 📊 Understanding the Output

After processing, you'll find:

```
data/summaries/meeting_20240204_143022/
├── meeting_summary.md     ← Human-readable summary
├── full_transcript.txt    ← Complete timestamped transcript
└── results.json           ← Structured data (for apps)
```

### meeting_summary.md
```markdown
# Meeting Summary

## Executive Summary
[Overview of the meeting]

## Key Decisions
- Decision 1
- Decision 2

## Action Items
- Action 1 (Owner: Speaker_1)
- Action 2 (Owner: Speaker_2)

## Open Questions
- Question 1

## Speaker Contributions
...
```

### results.json
```json
{
  "meeting_id": "meeting_20240204_143022",
  "executive_summary": "...",
  "decisions": [...],
  "action_items": [...],
  "speaker_summaries": [...]
}
```

## 🔧 Customization

### Custom Prompts

Edit `config/llm.yaml`:

```yaml
prompts:
  speaker_summary_system: |
    Your custom prompt here...
```

### Custom Quality Checks

Edit the quality control config or subclass the agent:

```python
class CustomQCAgent(QualityControlAgent):
    def run(self, state):
        # Your custom checks
        pass
```

### Add New Agents

1. Create agent in `agents/`
2. Add to workflow in `graph/workflow.py`
3. Update config

## 🐛 Common Issues

### "Cannot connect to Ollama"
```bash
# Start Ollama
ollama serve

# In another terminal, verify:
curl http://localhost:11434/api/tags
```

### "Pyannote authentication failed"
```bash
# Make sure token is set:
echo $HF_AUTH_TOKEN

# Accept terms at:
# https://huggingface.co/pyannote/speaker-diarization-3.1
```

### "CUDA out of memory"
```yaml
# Switch to CPU in config files
device: "cpu"

# Or use smaller models
whisper:
  model_size: "tiny"
```

### "Empty transcripts"
- Check audio format (WAV, MP3, M4A supported)
- Try larger Whisper model
- Verify audio quality

## 📈 Performance Tips

1. **Use caching**: Saves time on retries
2. **Start small**: Test with tiny model first
3. **GPU if available**: 3-5x faster
4. **Batch processing**: Process multiple meetings
5. **Clean audio**: Better input = better output

## 🎓 Next Steps

1. ✅ Read `README.md` for full documentation
2. ✅ Review `WORKFLOW.md` for architecture details
3. ✅ Check `config/` files for all options
4. ✅ Look at `pipelines/quick_start.py` for examples
5. ✅ Write tests in `tests/` for your use case

## 💬 Getting Help

- **Issues**: Check logs in `logs/` directory
- **Configuration**: Review `config/*.yaml` files
- **Examples**: See `pipelines/quick_start.py`
- **Architecture**: Read `WORKFLOW.md`

## 🎉 You're Ready!

Start transcribing meetings and let the AI handle the summaries!

```bash
python pipelines/run_meeting_transcriber.py your_meeting.mp3
```

Happy transcribing! 🎙️
