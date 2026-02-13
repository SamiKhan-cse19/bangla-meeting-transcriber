"""
Audio processing utilities.
"""
import librosa
import numpy as np
from pathlib import Path


def get_audio_duration(audio_path: str) -> float:
    """
    Get duration of an audio file in seconds.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Duration in seconds
    """
    duration = librosa.get_duration(path=audio_path)
    return duration


def estimate_audio_quality(audio_path: str) -> float:
    """
    Estimate audio quality based on SNR and other metrics.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Quality score between 0 and 1
    """
    # Load audio
    y, sr = librosa.load(audio_path, sr=None)
    
    # Calculate RMS energy
    rms = librosa.feature.rms(y=y)[0]
    
    # Calculate spectral centroid (indicator of clarity)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    
    # Calculate zero crossing rate (indicator of noise)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    
    # Simple heuristic: higher RMS and spectral centroid, lower ZCR = better quality
    rms_score = np.mean(rms) / np.max(rms) if np.max(rms) > 0 else 0
    zcr_score = 1 - (np.mean(zcr) / 0.5)  # Normalize
    
    # Weighted average
    quality = (rms_score * 0.5) + (zcr_score * 0.5)
    
    return np.clip(quality, 0, 1)


def convert_to_wav(input_path: str, output_path: str = None, sample_rate: int = 16000) -> str:
    """
    Convert audio file to WAV format.
    
    Args:
        input_path: Path to input audio file
        output_path: Path for output WAV file (optional)
        sample_rate: Target sample rate
        
    Returns:
        Path to output WAV file
    """
    from pydub import AudioSegment
    
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_frame_rate(sample_rate)
    
    if output_path is None:
        output_path = str(Path(input_path).with_suffix('.wav'))
    
    audio.export(output_path, format='wav')
    return output_path
