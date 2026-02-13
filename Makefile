.PHONY: help install install-dev test clean run

help:
	@echo "Meeting Transcriber - Make Commands"
	@echo "===================================="
	@echo "install      - Install package and dependencies"
	@echo "install-dev  - Install with development dependencies"
	@echo "test         - Run tests with pytest"
	@echo "test-cov     - Run tests with coverage report"
	@echo "clean        - Remove build artifacts and cache"
	@echo "run          - Run example transcription"
	@echo "setup-ollama - Pull required Ollama models"
	@echo "lint         - Run code linting"

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=. --cov-report=html --cov-report=term

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

run:
	python pipelines/quick_start.py

setup-ollama:
	@echo "Pulling Gemma2 9B model..."
	ollama pull gemma2:9b
	@echo "Done! Verify with: ollama list"

lint:
	flake8 agents/ models/ graph/ pipelines/ --max-line-length=100
	black --check agents/ models/ graph/ pipelines/

format:
	black agents/ models/ graph/ pipelines/

check: lint test
	@echo "All checks passed!"
