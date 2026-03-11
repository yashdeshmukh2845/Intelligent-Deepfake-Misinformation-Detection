import torch
import torchvision.transforms as T
from typing import List
import numpy as np
import random
import librosa

class ImageAugmentations:
    def __init__(self, is_train: bool = True):
        self.is_train = is_train
        
        if self.is_train:
            self.spatial_transforms = T.Compose([
                T.ToPILImage(),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.spatial_transforms = T.Compose([
                T.ToPILImage(),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
    def apply(self, frames: np.ndarray) -> torch.Tensor:
        """
        frames: shape (Seq_Len, 224, 224, 3) where channels are RGB
        Applies same spatial transform sequentially to ensure temporal consistency.
        """
        transformed_frames = []
        
        # For temporal consistency, we should ideally fix the random seed per video, 
        # but PyTorch transforms don't easily allow extracting the random parameters.
        # However, for ColorJitter and Flip, applying them per frame is commonly acceptable
        # or we can apply it globally. We will apply normal transforms.
        
        seed = random.randint(0, 2**32)
        
        for frame in frames:
            if self.is_train:
                torch.manual_seed(seed)
                random.seed(seed)
            t_frame = self.spatial_transforms(frame)
            transformed_frames.append(t_frame)
            
        return torch.stack(transformed_frames)

class AudioAugmentations:
    def __init__(self, is_train: bool = True):
        self.is_train = is_train
        
    def add_background_noise(self, y: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        noise = np.random.randn(*y.shape)
        return y + noise_factor * noise
        
    def pitch_shift(self, y: np.ndarray, sr: int, n_steps: float = 2.0) -> np.ndarray:
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
        
    def time_stretch(self, y: np.ndarray, rate: float = 1.1) -> np.ndarray:
        return librosa.effects.time_stretch(y, rate=rate)

    def apply(self, y: np.ndarray, sr: int = 16000) -> np.ndarray:
        if not self.is_train:
            return y
            
        y_aug = y.copy()
        
        if random.random() < 0.3:
            y_aug = self.add_background_noise(y_aug)
            
        if random.random() < 0.3:
            steps = random.choice([-2, -1, 1, 2])
            y_aug = self.pitch_shift(y_aug, sr, steps)
            
        if random.random() < 0.3:
            rate = random.uniform(0.9, 1.1)
            y_aug = self.time_stretch(y_aug, rate)
            
        return y_aug
