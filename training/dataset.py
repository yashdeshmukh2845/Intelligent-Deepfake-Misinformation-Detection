import os
import torch
from torch.utils.data import Dataset
import numpy as np
import logging

from preprocessing.video_processor import VideoProcessor
from rppg.extractor import RPPGExtractor
from audio.extractor import AudioExtractor
from training.augmentations import ImageAugmentations, AudioAugmentations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepfakeDataset(Dataset):
    def __init__(self, samples: list, is_train: bool = True, cache_dir: str = ".cache"):
        """
        samples: List of tuples (video_path, label)
        """
        self.samples = samples
        self.is_train = is_train
        
        self.video_processor = VideoProcessor(target_frames=64, img_size=224)
        self.rppg_extractor = RPPGExtractor(fps=30.0)
        self.audio_extractor = AudioExtractor(sample_rate=16000, duration=2.0)
        
        self.image_aug = ImageAugmentations(is_train=is_train)
        self.audio_aug = AudioAugmentations(is_train=is_train)
        
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def __len__(self):
        return len(self.samples)
        
    def _get_cache_path(self, video_path: str) -> str:
        # Generate a safe filename based on original path
        base_name = os.path.basename(video_path)
        safe_path = video_path.replace("/", "_").replace("\\", "_")
        return os.path.join(self.cache_dir, f"{safe_path}.npz")
        
    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        cache_path = self._get_cache_path(video_path)
        
        frames, rppg_sigs, audio_feats = None, None, None
        
        # Try to load from cache
        if os.path.exists(cache_path):
            try:
                data = np.load(cache_path)
                frames = data['frames']
                rppg_sigs = data['rppg_sigs']
                y_audio = data['y_audio'] # Load raw audio for augs
            except Exception as e:
                logger.warning(f"Failed to load cache for {video_path}: {e}")
                
        # If cache miss, extract everything
        if frames is None:
            # 1. Video extraction
            frames = self.video_processor.process_video(video_path)
            
            # 2. rPPG extraction
            rppg_sigs = self.rppg_extractor.process_video_frames(frames)
            
            # 3. Audio extraction (get raw audio to apply augmentations dynamically)
            temp_audio = f"temp_{idx}.wav"
            success = self.audio_extractor.extract_audio_from_video(video_path, temp_audio)
            if success:
                y_audio = self.audio_extractor.load_audio(temp_audio)
                if os.path.exists(temp_audio):
                    os.remove(temp_audio)
            else:
                y_audio = np.zeros(self.audio_extractor.target_length)
                
            # Save to cache
            try:
                np.savez_compressed(cache_path, frames=frames, rppg_sigs=rppg_sigs, y_audio=y_audio)
            except Exception as e:
                pass
                
        # 1. Apply Image Augmentations
        frames_tensor = self.image_aug.apply(frames) # (Seq_Len, 3, 224, 224)
        
        # 2. Add rPPG tensor format
        rppg_tensor = torch.tensor(rppg_sigs, dtype=torch.float32) # (Seq_Len, 9)
        
        # 3. Apply Audio Augmentations and compute features
        y_audio_aug = self.audio_aug.apply(y_audio, sr=16000)
        audio_features = self.audio_extractor.compute_features(y_audio_aug)
        audio_tensor = torch.tensor(audio_features, dtype=torch.float32) # (155, Time)
        
        label_tensor = torch.tensor([float(label)], dtype=torch.float32)
        
        return frames_tensor, rppg_tensor, audio_tensor, label_tensor
