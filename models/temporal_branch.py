import torch
import torch.nn as nn

class TemporalBranch(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, num_layers: int = 2):
        super(TemporalBranch, self).__init__()
        
        # Process a sequence of frame embeddings to capture temporal inconsistencies
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        # Output dim is hidden_dim * 2 because it's bidirectional
        self.output_dim = hidden_dim * 2
        
    def forward(self, x):
        """
        x: (Batch, Seq_Len, Input_Dim=768)
        Returns: (Batch, Output_Dim=512) representing the entire temporal sequence.
        """
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # We take the final hidden state from both directions.
        # hidden has shape: (num_layers * num_directions, Batch, Hidden_Dim)
        # 1st layer: forward, backward. 2nd layer: forward, backward.
        # We want the last layer's forward and backward hidden states.
        
        forward_hidden = hidden[-2, :, :]  # Last layer forward
        backward_hidden = hidden[-1, :, :] # Last layer backward
        
        # Concatenate them
        out = torch.cat((forward_hidden, backward_hidden), dim=1) # (Batch, hidden_dim * 2)
        
        return out
