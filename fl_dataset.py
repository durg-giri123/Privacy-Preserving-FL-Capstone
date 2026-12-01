import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def get_base_dataset(dataset_name="MNIST", data_dir="./data"):
    """
    Loads MNIST or CIFAR-10 datasets with appropriate normalization.
    """
    dataset_name = dataset_name.upper()
    if dataset_name == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_data = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
        test_data = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
        in_channels = 1
        num_classes = 10
    elif dataset_name == "CIFAR10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train_data = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
        test_data = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_test)
        in_channels = 3
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose 'MNIST' or 'CIFAR10'.")

    return train_data, test_data, in_channels, num_classes

def partition_non_iid_dirichlet(dataset, num_clients=10, alpha=0.1, seed=42):
    """
    Partitions the dataset among num_clients using a Dirichlet distribution (Dir(alpha)).
    - alpha = 0.1: Strong skew (each client holds data from only 1-2 classes) - Figure 4 in paper
    - alpha = 0.5: Mild skew
    - alpha = 1.0: Light skew / relatively uniform
    
    Returns:
        client_indices: dict mapping client_id -> list of dataset sample indices
        class_distribution: 2D array of shape [num_clients, num_classes] for visualization
    """
    np.random.seed(seed)
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    
    client_indices = {i: [] for i in range(num_clients)}
    class_distribution = np.zeros((num_clients, num_classes), dtype=int)
    
    for c in range(num_classes):
        idx_c = np.where(targets == c)[0]
        np.random.shuffle(idx_c)
        
        # Sample proportions from Dirichlet distribution
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        # Normalize and scale to available sample count
        proportions = np.array([p * (len(idx_j) < len(dataset) / num_clients) for p, idx_j in zip(proportions, client_indices.values())])
        if proportions.sum() == 0:
            proportions = np.repeat(1.0 / num_clients, num_clients)
        proportions = proportions / proportions.sum()
        
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        client_splits = np.split(idx_c, splits)
        
        for i in range(num_clients):
            client_indices[i].extend(client_splits[i].tolist())
            class_distribution[i, c] += len(client_splits[i])
            
    return client_indices, class_distribution

def build_federated_dataloaders(dataset_name="MNIST", num_clients=10, alpha=0.1, batch_size=32, seed=42):
    """
    Builds data loaders for all clients and central validation.
    Provides:
        - client_train_loaders: List of training DataLoaders for each client
        - client_test_loaders: List of personalized test DataLoaders for each client
        - global_test_loader: Single unbiased DataLoader for overall benchmark
        - class_distribution: Class sample breakdown matrix for plotting
        - in_channels: 1 or 3
        - num_classes: 10
    """
    train_data, test_data, in_channels, num_classes = get_base_dataset(dataset_name)
    
    train_client_indices, class_dist = partition_non_iid_dirichlet(
        train_data, num_clients=num_clients, alpha=alpha, seed=seed
    )
    
    test_client_indices, _ = partition_non_iid_dirichlet(
        test_data, num_clients=num_clients, alpha=alpha, seed=seed
    )
    
    client_train_loaders = [
        DataLoader(Subset(train_data, train_client_indices[i]), batch_size=batch_size, shuffle=True)
        for i in range(num_clients)
    ]
    
    client_test_loaders = [
        DataLoader(Subset(test_data, test_client_indices[i]), batch_size=batch_size, shuffle=False)
        for i in range(num_clients)
    ]
    
    global_test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    
    return client_train_loaders, client_test_loaders, global_test_loader, class_dist, in_channels, num_classes
