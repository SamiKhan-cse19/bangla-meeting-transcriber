"""
Ollama client for local LLM inference.
Handles communication with Ollama for summarization tasks.
"""
from typing import List, Dict, Optional, Any
import requests
import json
import logging

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama API."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma3n:e2b",
        timeout: int = 300
    ):
        """
        Initialize Ollama client.
        
        Args:
            base_url: Base URL for Ollama API
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        
        # Verify connection
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify that Ollama is running and accessible."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            logger.info(f"Connected to Ollama at {self.base_url}")
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running."
            )
    
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False
    ) -> str:
        """
        Generate text completion.
        
        Args:
            prompt: User prompt
            system: System prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            Generated text
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
            }
        }
        
        if system:
            payload["system"] = system
        
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            if stream:
                # Handle streaming response
                full_response = ""
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        full_response += data.get("response", "")
                return full_response
            else:
                return response.json()["response"]
                
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Chat completion with message history.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated response
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            }
        }
        
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            return response.json()["message"]["content"]
            
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            raise
    
    def summarize_speaker(
        self,
        speaker: str,
        utterances: List[str],
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Summarize a speaker's contributions.
        
        Args:
            speaker: Speaker identifier
            utterances: List of speaker's utterances
            context: Optional meeting context
            
        Returns:
            Dictionary with summary, action items, and key points
        """
        system_prompt = """You are an expert meeting analyst. Your task is to summarize 
a speaker's contributions to a meeting. Focus on:
- Key decisions and opinions
- Action items they committed to
- Important questions they raised
- Main points they made

Ignore fillers, pleasantries, and off-topic discussion."""

        utterances_text = "\n".join([f"- {u}" for u in utterances])
        
        prompt = f"""Analyze {speaker}'s contributions:

{utterances_text}

Provide a structured summary in the following JSON format:
{{
    "summary": "2-3 sentence overview of their contributions",
    "key_points": ["point 1", "point 2", ...],
    "action_items": ["action 1", "action 2", ...],
    "questions_raised": ["question 1", ...]
}}

Return ONLY valid JSON, no additional text."""

        if context:
            prompt = f"Meeting Context: {context}\n\n{prompt}"
        
        response = self.generate(
            prompt=prompt,
            system=system_prompt,
            temperature=0.3
        )
        
        # Parse JSON response
        try:
            # Extract JSON from response (handle potential markdown formatting)
            json_str = response.strip()
            if json_str.startswith("```json"):
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif json_str.startswith("```"):
                json_str = json_str.split("```")[1].split("```")[0].strip()
            
            result = json.loads(json_str)
            return result
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            # Return a fallback structure
            return {
                "summary": response[:200],
                "key_points": [],
                "action_items": [],
                "questions_raised": []
            }
    
    def summarize_meeting(
        self,
        speaker_summaries: List[Dict],
        meeting_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate overall meeting summary.
        
        Args:
            speaker_summaries: List of speaker summary dictionaries
            meeting_context: Optional meeting context/title
            
        Returns:
            Dictionary with executive summary, decisions, actions, questions
        """
        system_prompt = """You are an expert meeting analyst. Create a comprehensive 
meeting summary that captures the essence of the discussion, key decisions, 
action items, and open questions."""

        summaries_text = "\n\n".join([
            f"**{s['speaker']}**:\n{s['summary']}"
            for s in speaker_summaries
        ])
        
        prompt = f"""Create an executive summary of this meeting:

{summaries_text}

Provide a structured summary in JSON format:
{{
    "executive_summary": "3-5 sentence overview of the meeting",
    "key_decisions": ["decision 1", "decision 2", ...],
    "action_items": ["action 1 (owner)", "action 2 (owner)", ...],
    "open_questions": ["question 1", "question 2", ...],
    "next_steps": ["step 1", "step 2", ...]
}}

Return ONLY valid JSON."""

        if meeting_context:
            prompt = f"Meeting: {meeting_context}\n\n{prompt}"
        
        response = self.generate(
            prompt=prompt,
            system=system_prompt,
            temperature=0.3
        )
        
        # Parse JSON response
        try:
            json_str = response.strip()
            if json_str.startswith("```json"):
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif json_str.startswith("```"):
                json_str = json_str.split("```")[1].split("```")[0].strip()
            
            result = json.loads(json_str)
            return result
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            return {
                "executive_summary": response[:300],
                "key_decisions": [],
                "action_items": [],
                "open_questions": [],
                "next_steps": []
            }


if __name__ == "__main__":
    # Example usage
    client = OllamaClient()
    speaker_summary = client.summarize_speaker(
        speaker="Alice",
        utterances=[
            "I think we should focus on improving the user interface.",
            "We need to finalize the design by next week.",
            "Can we allocate more resources to this project?"
        ],
        context="Project kickoff meeting"
    )
    print("Speaker Summary:", speaker_summary)