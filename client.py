import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import flwr as fl

# 1. Define a basic Neural Network
class CapstoneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(self.flatten(x))

# 2. Setup the Flower Client Node
class FederatedNode(fl.client.NumPyClient):
    def __init__(self, model, loader):
        self.model = model
        self.loader = loader
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def get_parameters(self, config):
        # Extract weights to send to server
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        # Receive aggregated weights from server
        state_dict = {k: torch.tensor(v) for k, v in zip(self.model.state_dict().keys(), parameters)}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        
        # Train locally for 1 epoch
        for images, labels in self.loader:
            self.optimizer.zero_grad()
            predictions = self.model(images)
            loss = self.loss_fn(predictions, labels)
            loss.backward()
            print(f"Training on local data... Loss: {loss.item():.4f}")
            self.optimizer.step()
            
        return self.get_parameters(config={}), len(self.loader.dataset), {}

def run_client():
    # Load MNIST dataset
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = CapstoneModel()
    
    # Start the client
    print("Connecting to Central Server...")
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=FederatedNode(model, loader))

if __name__ == "__main__":
    run_client()