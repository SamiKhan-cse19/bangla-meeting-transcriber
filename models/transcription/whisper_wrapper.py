"""
Wrapper for Whisper speech recognition using transformers pipeline.
Loads custom HuggingFace Bengali ASR model.
"""
import torch
from transformers import pipeline
from transformers.pipelines.audio_utils import ffmpeg_read


class WhisperWrapper:
    def __init__(
        self,
        model_name: str = "bengaliAI/tugstugi_bengaliai-asr_whisper-medium",
        batch_size: int = 8,
        chunk_length_s: int = 30,
    ):
        self.batch_size = batch_size
        self.device = 0 if torch.cuda.is_available() else -1

        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=model_name,
            chunk_length_s=chunk_length_s,
            device=self.device,
        )

    def transcribe(self, audio_path: str) -> str:
        result = self.pipe(audio_path, batch_size=self.batch_size)
        return result["text"]


    def transcribe_bytes(self, audio_bytes: bytes):
        audio = ffmpeg_read(audio_bytes, self.pipe.feature_extractor.sampling_rate)
        inputs = {
            "array": audio,
            "sampling_rate": self.pipe.feature_extractor.sampling_rate
        }

        result = self.pipe(inputs, batch_size=self.batch_size)
        return result["text"]


if __name__ == "__main__":
    whisper = WhisperWrapper()

    result = whisper.transcribe("data/downloads/test_audio_1_converted.wav")
    print(result["text"])
