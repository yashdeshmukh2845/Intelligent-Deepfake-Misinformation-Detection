import os
import subprocess
import librosa
import numpy as np
from typing import Optional

class AudioExtractor:
    def __init__(self, sample_rate: int = 16000, duration: float = 2.0):
        self.sample_rate = sample_rate
        # Target duration ensures feature matrices map stably
        self.target_length = int(sample_rate * duration)

    def extract_audio_from_video(self, video_path: str, temp_audio_path: str = "temp.wav") -> bool:
        """Extracts audio track from an MP4 file to a temporary WAV using ffmpeg."""
        # Use simple os.system or subprocess to handle ffmpeg wrapper internally
        try:
            command = [
                "ffmpeg", "-y", "-i", video_path, 
                "-vn", "-acodec", "pcm_s16le", 
                "-ar", str(self.sample_rate), 
                "-ac", "1", temp_audio_path
            ]
            # Pipe output to DevNull to avoid polluting terminal buffers
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return os.path.exists(temp_audio_path)
        except Exception:
            return False

    def load_audio(self, audio_path: str) -> np.ndarray:
        """Loads fixed length audio with zero-padding or truncation."""
        try:
            # load mono audio
            y, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            
            # Pad or truncate to fixed length
            if len(y) > self.target_length:
                y = y[:self.target_length]
            else:
                padding = self.target_length - len(y)
                y = np.pad(y, (0, padding), 'constant')
            return y
        except Exception:
            # Return silence if reading totally failed
            return np.zeros(self.target_length)

    def compute_features(self, y: np.ndarray) -> np.ndarray:
        """
        Computes Deepfake detection acoustic features.
        Calculates: MFCC, Mel Spectrogram, Spectral Contrast.
        Returns a flattened or stacked descriptor tensor.
        """
        # 1. Mel Spectrogram (shape: 128, T)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=self.sample_rate, n_mels=128, fmax=8000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # 2. MFCC (shape: 20, T)
        mfcc = librosa.feature.mfcc(S=mel_spec_db, n_mfcc=20)
        
        # 3. Spectral Contrast (shape: 7, T)
        contrast = librosa.feature.spectral_contrast(S=np.abs(librosa.stft(y)), sr=self.sample_rate)
        
        # We can concatenate these vertically along the frequency/descriptor axis
        # shape: (128 + 20 + 7, T) = (155, T)
        features = np.vstack([mel_spec_db, mfcc, contrast])
        
        return features

    def process_video(self, video_path: str) -> np.ndarray:
        """
        High level API returning shape (155, Time_steps)
        """
        temp_audio = f"temp_{os.path.basename(video_path)}.wav"
        success = self.extract_audio_from_video(video_path, temp_audio)
        
        if success:
            y = self.load_audio(temp_audio)
            try:
                os.remove(temp_audio)
            except Exception:
                pass
        else:
            y = np.zeros(self.target_length)
            
        features = self.compute_features(y)
        
        # To match typical conv networks or transformers, we often return features as (Channels=1, Freq=155, Time=T)
        # We'll return (155, T) and let the PyTorch dataset expand dimensions as needed.
        return features
