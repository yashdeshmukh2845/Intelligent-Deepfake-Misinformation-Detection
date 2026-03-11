import os
import glob
from pathlib import Path
from typing import List, Tuple, Dict
import random

class FFppDatasetLoader:
    """
    Loader for the FaceForensics++ Dataset.
    Expects structure:
    - original_sequences/
    - manipulated_sequences/
        - Deepfakes/
        - Face2Face/
        - FaceSwap/
        - NeuralTextures/
    """
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.real_dir = self.root_dir / "original_sequences"
        self.fake_dirs = [
            self.root_dir / "manipulated_sequences" / "Deepfakes",
            self.root_dir / "manipulated_sequences" / "Face2Face",
            self.root_dir / "manipulated_sequences" / "FaceSwap",
            self.root_dir / "manipulated_sequences" / "NeuralTextures",
        ]

    def get_video_paths(self) -> List[Tuple[str, int]]:
        """Returns a list of (video_path, label) where 0=real, 1=fake"""
        samples = []
        
        # Load real videos
        if self.real_dir.exists():
            for root, _, files in os.walk(self.real_dir):
                for file in files:
                    if file.endswith(('.mp4', '.avi')):
                        samples.append((os.path.join(root, file), 0))
        
        # Load fake videos
        for fake_dir in self.fake_dirs:
            if fake_dir.exists():
                for root, _, files in os.walk(fake_dir):
                    for file in files:
                        if file.endswith(('.mp4', '.avi')):
                            samples.append((os.path.join(root, file), 1))
        return samples

class FakeAVCelebLoader:
    """
    Loader for the FakeAVCeleb Dataset.
    Expects structure:
    - RealVideo-RealAudio/
    - FakeVideo-RealAudio/
    - RealVideo-FakeAudio/
    - FakeVideo-FakeAudio/
    """
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        
    def get_video_paths(self) -> List[Tuple[str, int]]:
        """Returns a list of (video_path, label) where 0=real, 1=fake"""
        samples = []
        
        real_dir = self.root_dir / "RealVideo-RealAudio"
        fake_dirs = [
            self.root_dir / "FakeVideo-RealAudio",
            self.root_dir / "RealVideo-FakeAudio",
            self.root_dir / "FakeVideo-FakeAudio"
        ]
        
        if real_dir.exists():
            for root, _, files in os.walk(real_dir):
                for file in files:
                    if file.endswith(('.mp4', '.avi')):
                        samples.append((os.path.join(root, file), 0))
                        
        for fake_dir in fake_dirs:
            if fake_dir.exists():
                for root, _, files in os.walk(fake_dir):
                    for file in files:
                        if file.endswith(('.mp4', '.avi')):
                            samples.append((os.path.join(root, file), 1))
                            
        return samples

def get_all_dataset_samples(ffpp_path: str, fakeav_path: str, max_samples: int = None) -> List[Tuple[str, int]]:
    """Combines metadata from both datasets and optionally subsets."""
    samples = []
    
    if os.path.exists(ffpp_path):
        ff_loader = FFppDatasetLoader(ffpp_path)
        samples.extend(ff_loader.get_video_paths())
        
    if os.path.exists(fakeav_path):
        fakeav_loader = FakeAVCelebLoader(fakeav_path)
        samples.extend(fakeav_loader.get_video_paths())
        
    # Shuffle predictably or randomly as needed
    random.seed(42)
    random.shuffle(samples)
    
    if max_samples and max_samples < len(samples):
        samples = samples[:max_samples]
        
    return samples
