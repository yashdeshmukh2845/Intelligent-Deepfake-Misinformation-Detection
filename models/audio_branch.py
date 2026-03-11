import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (Seq_Len, Batch, d_model)
        x = x + self.pe[:x.size(0)]
        return x

class AudioBranch(nn.Module):
    def __init__(self, input_features: int = 155, conv_out: int = 128, transformer_heads: int = 4):
        """
        Input features default to 155 (128 Mel + 20 MFCC + 7 Contrast)
        """
        super(AudioBranch, self).__init__()
        
        # CNN to reduce dimensionality and extract local spectral patterns
        self.conv = nn.Sequential(
            nn.Conv1d(input_features, conv_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_out),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(conv_out, conv_out, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_out),
            nn.ReLU()
        )
        
        # Transformer encoder for global sequence context
        self.pos_encoder = PositionalEncoding(d_model=conv_out)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=conv_out, nhead=transformer_heads, dim_feedforward=conv_out*2, dropout=0.3
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.output_dim = conv_out
        
    def forward(self, x):
        """
        x: (Batch, Features=155, Time_steps)
        Returns: (Batch, Output_Dim=128)
        """
        # x is (Batch, Freq, Time)
        cnn_out = self.conv(x) # (Batch, conv_out, Time/2)
        
        # Prepare for transformer: (Seq_Len, Batch, d_model)
        trans_in = cnn_out.permute(2, 0, 1) # (Time/2, Batch, conv_out)
        
        trans_in = self.pos_encoder(trans_in)
        trans_out = self.transformer(trans_in) # (Time/2, Batch, conv_out)
        
        # Global average pooling over time
        # (Batch, conv_out, Time/2)
        trans_out = trans_out.permute(1, 2, 0)
        pooled = torch.mean(trans_out, dim=2) # (Batch, conv_out)
        
        return pooled
