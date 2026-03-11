import torch
import torch.nn as nn

class RPPGBranch(nn.Module):
    def __init__(self, input_channels: int = 9, hidden_dim: int = 128):
        super(RPPGBranch, self).__init__()
        
        # Input shape expected: (Batch, Channels=9, Seq_Len)
        
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=input_channels, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        
        self.lstm = nn.LSTM(
            input_size=64, # Because out_channels of last conv is 64
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        self.output_dim = hidden_dim * 2 # Bidirectional
        
    def forward(self, x):
        """
        x: (Batch, Seq_Len, Input_Channels=9)
        Returns: (Batch, Output_Dim=256)
        """
        # Reshape for Conv1D: (Batch, Channels, Seq_Len)
        x = x.transpose(1, 2)
        
        conv_out = self.conv_layers(x)
        
        # Reshape for LSTM: (Batch, Seq_Len_pool, Channels)
        lstm_in = conv_out.transpose(1, 2)
        
        lstm_out, (hidden, cell) = self.lstm(lstm_in)
        
        forward_hidden = hidden[0, :, :]
        backward_hidden = hidden[1, :, :]
        
        out = torch.cat((forward_hidden, backward_hidden), dim=1) # (Batch, 256)
        
        return out
