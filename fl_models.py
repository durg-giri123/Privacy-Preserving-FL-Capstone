import torch
import torch.nn as nn

class FederatedSplitCNN(nn.Module):
    """
    Split CNN architecture as specified in the research paper:
    - Shared Body: Convolutional layers with GroupNorm (DP-compatible) + feature layer.
      Communicated with and aggregated by the central server.
    - Personal Head: Final classification layer.
      Remains entirely local to each client device (never sent to the server)
      to adapt to local client data and mitigate client drift under Non-IID skew.
    """
    def __init__(self, in_channels=1, num_classes=10, hidden_dim=64):
        super(FederatedSplitCNN, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # Shared Body (Trained collaboratively, aggregated by server)
        # Using GroupNorm instead of BatchNorm as mandated for Differential Privacy (Opacus compatibility)
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Flatten()
        )
        
        # Feature dimension after 2 pooling layers
        # For 28x28 (MNIST): 28 -> 14 -> 7 => 32 * 7 * 7 = 1568
        # For 32x32 (CIFAR-10): 32 -> 16 -> 8 => 32 * 8 * 8 = 2048
        feature_dim = 32 * 7 * 7 if in_channels == 1 else 32 * 8 * 8
        
        self.feature_layer = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Personal Head (Kept strictly on client, absorbs local label skew)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        features = self.body(x)
        features = self.feature_layer(features)
        out = self.head(features)
        return out

    def get_body_parameters(self):
        """Returns the state dict of the shared body only (to be compressed & sent to server)"""
        body_dict = {}
        for k, v in self.body.state_dict().items():
            body_dict[f"body.{k}"] = v.clone()
        for k, v in self.feature_layer.state_dict().items():
            body_dict[f"feature_layer.{k}"] = v.clone()
        return body_dict

    def set_body_parameters(self, body_state_dict):
        """Updates the shared body from server update without overwriting the personal head"""
        b_dict = {}
        f_dict = {}
        for k, v in body_state_dict.items():
            if k.startswith("body."):
                b_dict[k[5:]] = v
            elif k.startswith("feature_layer."):
                f_dict[k[14:]] = v
        self.body.load_state_dict(b_dict, strict=True)
        self.feature_layer.load_state_dict(f_dict, strict=True)

    def get_head_parameters(self):
        """Returns the private personal head parameters"""
        return {k: v.clone() for k, v in self.head.state_dict().items()}

    def set_head_parameters(self, head_state_dict):
        self.head.load_state_dict(head_state_dict, strict=True)

    def count_parameters(self):
        body_params = sum(p.numel() for p in self.body.parameters()) + sum(p.numel() for p in self.feature_layer.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        return {"body_params": body_params, "head_params": head_params, "total": body_params + head_params}
