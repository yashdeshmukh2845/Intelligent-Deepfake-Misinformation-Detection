import torch
import torchvision.transforms as T
import numpy as np

from models.fusion import MultimodalDeepfakeDetector
from preprocessing.video_processor import VideoProcessor
from rppg.extractor import RPPGExtractor
from audio.extractor import AudioExtractor

class DeepfakeInferencePipeline:
    def __init__(self, model_path: str = None, device: str = None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.model = MultimodalDeepfakeDetector().to(self.device)
        
        if model_path is not None:
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            except Exception as e:
                print(f"Warning: Could not load model weights from {model_path}. Using untrained model bounds for testing. Error: {e}")
                
        self.model.eval()
        
        self.video_processor = VideoProcessor(target_frames=64, img_size=224)
        self.rppg_extractor = RPPGExtractor(fps=30.0)
        self.audio_extractor = AudioExtractor(sample_rate=16000, duration=2.0)
        
        self.spatial_transforms = T.Compose([
            T.ToPILImage(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def prepare_video(self, frames: np.ndarray) -> torch.Tensor:
        transformed = [self.spatial_transforms(f) for f in frames]
        return torch.stack(transformed).unsqueeze(0).to(self.device) # Add batch dimension

    def check_deepfake(self, video_path: str) -> dict:
        """
        Runs the end-to-end multimodal deepfake detection pipeline.
        """
        # 1. Video Frames
        frames = self.video_processor.process_video(video_path)
        frames_tensor = self.prepare_video(frames) # (1, 64, 3, 224, 224)
        
        # 2. rPPG signals
        rppg_sigs = self.rppg_extractor.process_video_frames(frames)
        rppg_tensor = torch.tensor(rppg_sigs, dtype=torch.float32).unsqueeze(0).to(self.device) # (1, 64, 9)
        
        # 3. Audio Features
        temp_audio = f"infer_temp.wav"
        success = self.audio_extractor.extract_audio_from_video(video_path, temp_audio)
        if success:
            y = self.audio_extractor.load_audio(temp_audio)
            try:
                import os; os.remove(temp_audio)
            except:
                pass
        else:
            y = np.zeros(self.audio_extractor.target_length)
            
        audio_features = self.audio_extractor.compute_features(y)
        audio_tensor = torch.tensor(audio_features, dtype=torch.float32).unsqueeze(0).to(self.device) # (1, 155, Time)
        
        # Run inference
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=(self.device == 'cuda')):
                output = self.model(frames_tensor, rppg_tensor, audio_tensor)
                prob = output.item()
                
        is_fake = prob > 0.5
        
        return {
            "prediction": "fake" if is_fake else "real",
            "confidence": round(prob if is_fake else 1 - prob, 4),
            "probability": round(prob, 4)
        }
