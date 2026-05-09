import torch
import torch.nn as nn

class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) architecture.
    A fully connected feed-forward neural network.
    """
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=1, num_layers=5):
        super(PINN, self).__init__()
        
        # Define the network architecture
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights (Xavier initialization is common for Tanh)
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
    def forward(self, t, x):
        """
        Forward pass of the PINN.
        t: Time coordinates (N, 1)
        x: Spatial coordinates (N, 1)
        Returns:
        u: Predicted system state (N, 1)
        """
        # Concatenate inputs
        inputs = torch.cat([t, x], dim=1)
        # Predict u(t, x)
        u = self.network(inputs)
        return u
