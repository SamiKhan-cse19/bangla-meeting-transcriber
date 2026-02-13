# Changelog

All notable changes to the Meeting Transcriber project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-02-04

### Added
- Initial release of Meeting Transcriber
- LangGraph-based agentic workflow with 6 specialized agents:
  - Diarization Agent (pyannote.audio)
  - Segmentation Agent
  - Transcription Agent (Whisper)
  - Speaker Summary Agent (Gemma via Ollama)
  - Meeting Summary Agent (Gemma via Ollama)
  - Quality Control Agent with retry logic
- Multi-layer caching system for efficient reprocessing
- YAML-based configuration system
- Complete Python package structure
- Comprehensive documentation (README, Getting Started, Workflow)
- Unit tests with pytest
- Docker support with docker-compose
- Batch processing capability
- Command-line interface
- Structured outputs (Markdown + JSON)
- Logging system with file and console handlers

### Features
- Speaker diarization with pyannote
- Speech-to-text with Whisper (multiple model sizes)
- Local LLM summarization with Gemma via Ollama
- Intelligent quality control with retry logic
- Per-speaker summaries with action items
- Executive meeting summaries with decisions
- Caching at diarization, transcription, and summary levels
- Error handling and graceful degradation
- Processing time tracking
- Speaker statistics

### Configuration
- Diarization settings (model, device, cache)
- Transcription settings (Whisper model size, device)
- LLM settings (Ollama model, temperature)
- Quality control thresholds
- Logging configuration

## [Unreleased]

### Planned Features
- Gemma ASR support as alternative to Whisper
- Real-time streaming transcription
- Multi-language support
- Speaker identification (beyond labels)
- Calendar system integration
- Web UI interface
- REST API
- Cloud deployment guides (AWS, GCP, Azure)
- Advanced analytics dashboard
- Export to multiple formats (PDF, DOCX, etc.)
- Meeting comparison and trends
- Custom vocabulary support
- Speaker role detection
- Emotion analysis
- Topic modeling
- Automatic meeting scheduling recommendations

### Improvements Planned
- GPU optimization
- Faster caching strategies
- Better error recovery
- Enhanced quality metrics
- More comprehensive tests
- Performance benchmarks
- Memory optimization for long meetings
- Incremental processing for streaming
- Better speaker merging logic
- Custom prompt templates

### Known Issues
- Gemma ASR not yet implemented (placeholder only)
- Large meetings (>2 hours) may require significant memory
- GPU support requires CUDA setup
- Ollama must be running separately
- Some tests require actual audio files
- Docker image is quite large due to dependencies

## Version History

- **0.1.0** (2024-02-04) - Initial release with core functionality
