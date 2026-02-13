"""
Downloader for audios from YouTube links.
Downloads and converts to 16kHz mono WAV (pyannote-ready).
"""
import os
import subprocess
from typing import List
import logging

logger = logging.getLogger(__name__)


def download_from_youtube(
    url: str,
    output_dir: str = "data/downloads",
    sample_rate: int = 16000,
    verbose: bool = False
) -> str:
    """
    Download audio from a YouTube URL and convert to 16kHz mono WAV.

    Args:
        url: YouTube video URL
        output_dir: Directory to save the downloaded audio
        sample_rate: Target sampling rate (default: 16000)
        verbose: Whether to print verbose output from yt-dlp

    Returns:
        Path to the downloaded WAV file
    """
    os.makedirs(output_dir, exist_ok=True)

    output_template = os.path.join(output_dir, "%(title)s.%(ext)s")

    command = [
        "yt-dlp",
        "-f", "bestaudio",
        "-x",  # Extract audio
        "--audio-format", "wav",
        "--postprocessor-args",
        f"-ac 1 -ar {sample_rate}",
        "-o",
        output_template,
        url,
    ]

    if verbose:
        logger.info(f"Running command: {' '.join(command)}")

    try:
        result = subprocess.run(
            command,
            capture_output=not verbose,
            text=True,
            check=True
        )

        if verbose:
            logger.info(result.stdout)

        # Find newest WAV file in directory
        wav_files = [
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.endswith(".wav")
        ]

        if not wav_files:
            raise FileNotFoundError("Downloaded WAV file not found.")

        # Return most recently created file
        latest_file = max(wav_files, key=os.path.getctime)

        logger.info(f"Downloaded and converted: {latest_file}")
        return latest_file

    except subprocess.CalledProcessError as e:
        logger.error(f"yt-dlp failed: {e.stderr}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download audio from YouTube and convert to 16kHz mono WAV"
    )
    parser.add_argument("url", help="YouTube video URL to download")
    parser.add_argument(
        "--output-dir",
        default="data/downloads",
        help="Directory to save downloaded audio"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sampling rate (default: 16000)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    try:
        audio_path = download_from_youtube(
            url=args.url,
            output_dir=args.output_dir,
            sample_rate=args.sample_rate,
            verbose=args.verbose
        )
        logger.info(f"Audio downloaded successfully: {audio_path}")
        print(audio_path)
    except Exception as e:
        logger.error(f"Failed to download audio: {e}")
        raise