import torch
import torch.nn as nn
from .video_branch import VideoBranch
from .temporal_branch import TemporalBranch
from .rppg_branch import RPPGBranch
from .audio_branch import AudioBranch

class AttentionFusion(nn.Module):
    def __init__(self, feature_dim: int):
        super(AttentionFusion, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, features):
        """
        features: (Batch, Num_Modalities, Feature_Dim)
        """
        attn_weights = self.attention(features) # (B, Num_Modalities, 1)
        weighted_features = features * attn_weights
        
        # Sum across modalities
        fused = torch.sum(weighted_features, dim=1) # (B, Feature_Dim)
        return fused

class MultimodalDeepfakeDetector(nn.Module):
    def __init__(self):
        super(MultimodalDeepfakeDetector, self).__init__()
        
        # Instantiate branches
        self.video_branch = VideoBranch(pretrained=True, freeze_base=False)
        self.temporal_branch = TemporalBranch(input_dim=self.video_branch.embedding_dim)
        self.rppg_branch = RPPGBranch()
        self.audio_branch = AudioBranch()
        
        # Output dimensions of each branch:
        # temporal: 512
        # rppg: 256
        # audio: 128
        
        # To use self-attention effectively, we project them to a common dimension
        self.common_dim = 256
        
        self.proj_temporal = nn.Linear(self.temporal_branch.output_dim, self.common_dim)
        self.proj_rppg = nn.Linear(self.rppg_branch.output_dim, self.common_dim)
        self.proj_audio = nn.Linear(self.audio_branch.output_dim, self.common_dim)
        
        self.fusion = AttentionFusion(feature_dim=self.common_dim)
        
        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.common_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, video_frames, rppg_signals, audio_features):
        """
        video_frames: (Batch, Seq_Len=64, C=3, H=224, W=224)
        rppg_signals: (Batch, Seq_Len=64, Channels=9)
        audio_features: (Batch, Freq=155, Time)
        """
        B, S, C, H, W = video_frames.shape
        
        # 1. Video & Temporal Branch
        # Flatten batch and seq to process frames independently through ViT
        frames_flat = video_frames.view(B * S, C, H, W)
        vit_out = self.video_branch(frames_flat) # (B * S, 768)
        vit_out = vit_out.view(B, S, -1) # (Batch, Seq_Len, 768)
        
        temporal_features = self.temporal_branch(vit_out) # (Batch, 512)
        
        # 2. rPPG Branch
        rppg_features = self.rppg_branch(rppg_signals) # (Batch, 256)
        
        # 3. Audio Branch
        audio_features_out = self.audio_branch(audio_features) # (Batch, 128)
        
        # Project to common dimension
        t_proj = self.proj_temporal(temporal_features).unsqueeze(1) # (B, 1, 256)
        r_proj = self.proj_rppg(rppg_features).unsqueeze(1) # (B, 1, 256)
        a_proj = self.proj_audio(audio_features_out).unsqueeze(1) # (B, 1, 256)
        
        # Stack modalities: (Batch, 3, 256)
        stacked_features = torch.cat([t_proj, r_proj, a_proj], dim=1)
        
        # Fuse
        fused_features = self.fusion(stacked_features) # (Batch, 256)
        
        # Final Classification
        out = self.classifier(fused_features) # (Batch, 1)
        
        return out
