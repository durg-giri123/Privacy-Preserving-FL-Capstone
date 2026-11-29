import time
import copy
import numpy as np
import torch
import torch.nn as nn
from fl_models import FederatedSplitCNN
from fl_dataset import build_federated_dataloaders
from fl_compression import BandwidthTierManager, ClientErrorFeedbackBuffer, StochasticQuantizer8Bit

def flatten_params(state_dict):
    """Flattens a state dict of tensors into a 1D tensor"""
    return torch.cat([v.flatten() for v in state_dict.values()])

def unflatten_params(flat_tensor, template_state_dict):
    """Reconstructs state dict from a 1D flat tensor matching template shapes"""
    new_state = {}
    current_idx = 0
    for k, v in template_state_dict.items():
        numel = v.numel()
        new_state[k] = flat_tensor[current_idx:current_idx + numel].view_as(v).clone()
        current_idx += numel
    return new_state

class FederatedSimulationEngine:
    """
    Executes federated rounds according to the research paper specifications.
    Evaluates:
    - Average accuracy across clients
    - Worst 10% client accuracy
    - Total communication data (Downloads + Uploads)
    - Simulated wall-clock communication time
    """
    def __init__(
        self,
        dataset_name="MNIST",
        num_clients=10,
        alpha=0.1,  # Skew level: 0.1 (strong), 0.5 (mild), 1.0 (light)
        num_rounds=10,
        local_epochs=2,
        lr=0.01,
        mode="proposed",  # "proposed", "fedavg", "fedprox", "fedper", "no_head", "no_leftovers", etc.
        dp_noise_std=0.01,
        dp_clipping=1.0,
        seed=42
    ):
        self.dataset_name = dataset_name
        self.num_clients = num_clients
        self.alpha = alpha
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.lr = lr
        self.mode = mode
        self.dp_noise_std = dp_noise_std
        self.dp_clipping = dp_clipping
        self.seed = seed

        # Load partitioned data
        (
            self.train_loaders,
            self.test_loaders,
            self.global_test_loader,
            self.class_dist,
            self.in_channels,
            self.num_classes
        ) = build_federated_dataloaders(dataset_name, num_clients, alpha=alpha, seed=seed)

        # Setup global server model
        self.server_model = FederatedSplitCNN(self.in_channels, self.num_classes)
        self.body_template = self.server_model.get_body_parameters()
        self.flat_body_len = flatten_params(self.body_template).numel()

        # Bandwidth tier manager
        self.tier_manager = BandwidthTierManager(num_clients, seed=seed)
        self.quantizer = StochasticQuantizer8Bit(num_bits=8)

        # Client-specific states
        self.client_models = [FederatedSplitCNN(self.in_channels, self.num_classes) for _ in range(num_clients)]
        # Initialize client models with server body
        for cm in self.client_models:
            cm.set_body_parameters(self.body_template)

        # Client error feedback buffers
        self.client_buffers = [ClientErrorFeedbackBuffer(self.flat_body_len) for _ in range(num_clients)]

        # History log
        self.history = {
            "round": [],
            "avg_accuracy": [],
            "worst_10_accuracy": [],
            "global_accuracy": [],
            "data_download_mb": [],
            "data_upload_mb": [],
            "total_data_mb": [],
            "data_saved_pct": [],
            "simulated_time_s": []
        }

        # Track previous global update for server-guided exploration
        self.prev_global_update = torch.zeros(self.flat_body_len)
        self.cumulative_data_mb = 0.0

    def evaluate_clients(self):
        """
        Evaluates each client on its own test partition (to capture personalization & worst-10% performance).
        """
        client_accuracies = []
        criterion = nn.CrossEntropyLoss()

        for i in range(self.num_clients):
            model = self.client_models[i]
            loader = self.test_loaders[i]
            model.eval()
            correct = 0
            total = 0

            with torch.no_grad():
                for images, labels in loader:
                    outputs = model(images)
                    preds = torch.argmax(outputs, dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)

            acc = (correct / total * 100.0) if total > 0 else 0.0
            client_accuracies.append(acc)

        client_accuracies = np.array(client_accuracies)
        avg_acc = float(np.mean(client_accuracies))
        
        # Worst 10% clients
        worst_count = max(1, int(np.ceil(0.10 * self.num_clients)))
        sorted_accs = np.sort(client_accuracies)
        worst_10_acc = float(np.mean(sorted_accs[:worst_count]))

        # Global test accuracy (on shared test set)
        self.server_model.eval()
        g_correct = 0
        g_total = 0
        with torch.no_grad():
            for images, labels in self.global_test_loader:
                outputs = self.server_model(images)
                preds = torch.argmax(outputs, dim=1)
                g_correct += (preds == labels).sum().item()
                g_total += labels.size(0)
        global_acc = float(g_correct / g_total * 100.0) if g_total > 0 else 0.0

        return avg_acc, worst_10_acc, global_acc, client_accuracies

    def run_simulation(self, status_callback=None):
        """
        Runs full federated simulation over num_rounds.
        status_callback(round_idx, metrics_dict) can be used by Streamlit for live updates.
        """
        # Baseline full model size in Megabytes (32-bit float = 4 bytes per param)
        full_model_bytes = self.flat_body_len * 4.0
        full_model_mb = full_model_bytes / (1024 * 1024)

        for r in range(1, self.num_rounds + 1):
            round_start = time.time()
            server_body = self.server_model.get_body_parameters()
            server_body_flat = flatten_params(server_body)

            # Generate server labels from previous global update
            server_labels = self.tier_manager.generate_server_entry_labels(self.prev_global_update)

            # 1. Download Phase
            # In Proposed: 8-bit download (1 MB) + 2-bit labels (0.25 MB) = 0.3375 of full model
            # In FedAvg: 32-bit download = 1.0 of full model
            if self.mode == "fedavg":
                download_mb_per_client = full_model_mb
            elif self.mode == "full_32bit_download":
                download_mb_per_client = full_model_mb
            else:
                # 8-bit model (1 byte/param) + 2-bit labels (0.25 bytes/param)
                download_mb_per_client = (self.flat_body_len * 1.25) / (1024 * 1024)

            # 2. Local Training Phase on each client
            client_updates = []
            client_weights = []
            round_upload_mb = 0.0
            round_max_transfer_time = 0.0

            for i in range(self.num_clients):
                client_model = self.client_models[i]
                tier = self.tier_manager.get_client_tier(i)
                tier_info = BandwidthTierManager.TIERS[tier]

                # Update shared body from server
                if self.mode == "no_head":
                    # Head is not personal, overwritten each round
                    client_model.load_state_dict(self.server_model.state_dict())
                else:
                    client_model.set_body_parameters(server_body)

                # Local training loop
                optimizer = torch.optim.SGD(client_model.parameters(), lr=self.lr, momentum=0.9)
                criterion = nn.CrossEntropyLoss()
                client_model.train()

                for epoch in range(self.local_epochs):
                    for images, labels in self.train_loaders[i]:
                        optimizer.zero_grad()
                        preds = client_model(images)
                        loss = criterion(preds, labels)

                        # FedProx regularization
                        if self.mode == "fedprox":
                            prox_term = 0.0
                            for w, w_g in zip(client_model.body.parameters(), self.server_model.body.parameters()):
                                prox_term += ((w - w_g) ** 2).sum()
                            loss += (0.01 / 2.0) * prox_term

                        loss.backward()
                        optimizer.step()

                # Compute local update for shared body: Delta_W = W_client - W_server
                trained_body_flat = flatten_params(client_model.get_body_parameters())
                delta_w = trained_body_flat - server_body_flat

                # 3. Compression & Error Feedback
                if self.mode == "fedavg" or self.mode == "fedper":
                    # Full 32-bit update, no compression
                    transmitted_delta = delta_w
                    upload_mb = full_model_mb
                elif self.mode == "no_leftovers":
                    # Direct compression without buffer
                    dummy_buf = ClientErrorFeedbackBuffer(self.flat_body_len)
                    transmitted_delta, _, _, _ = dummy_buf.process_and_compress(delta_w, tier, server_labels)
                    upload_mb = (tier_info["ratio"] * self.flat_body_len * 1.0) / (1024 * 1024)
                elif self.mode == "same_upload":
                    # Uniform 10% upload for all clients
                    transmitted_delta, _, _, _ = self.client_buffers[i].process_and_compress(delta_w, 2, server_labels)
                    upload_mb = (0.10 * self.flat_body_len * 1.0) / (1024 * 1024)
                else:
                    # Proposed Method: Tiered Bandwidth + Error Feedback + 8-bit Quantization
                    dp_clip = self.dp_clipping if "dp" in self.mode else None
                    transmitted_delta, _, _, _ = self.client_buffers[i].process_and_compress(
                        delta_w, tier, server_labels, clipping_norm=dp_clip
                    )
                    upload_mb = (tier_info["ratio"] * self.flat_body_len * 1.0) / (1024 * 1024)

                client_updates.append(transmitted_delta)
                client_weights.append(len(self.train_loaders[i].dataset))
                round_upload_mb += upload_mb

                # Compute communication time for this client:
                up_speed_mb_s = (tier_info["speed_mbps"]) / 8.0
                down_speed_mb_s = (tier_info["speed_mbps"] * 2.0) / 8.0  # Download is 2x upload speed
                client_comm_time = (download_mb_per_client / down_speed_mb_s) + (upload_mb / up_speed_mb_s)
                if client_comm_time > round_max_transfer_time:
                    round_max_transfer_time = client_comm_time

            # 4. Server Aggregation (Weighted Average)
            total_samples = sum(client_weights)
            aggregated_update = torch.zeros_like(server_body_flat)
            for upd, n_k in zip(client_updates, client_weights):
                aggregated_update += upd * (n_k / total_samples)

            # Apply Differential Privacy noise if active
            if "dp" in self.mode and self.mode != "proposed_no_dp":
                # Gaussian noise added to server update
                noise = torch.randn_like(aggregated_update) * self.dp_noise_std
                aggregated_update += noise

            # Update Server Global Body
            new_server_body_flat = server_body_flat + aggregated_update
            self.server_model.set_body_parameters(unflatten_params(new_server_body_flat, self.body_template))
            self.prev_global_update = aggregated_update.clone()

            # Synchronize server head with average for centralized evaluation
            if self.mode == "no_head" or self.mode == "fedavg":
                avg_head_state = {}
                for k in self.client_models[0].head.state_dict().keys():
                    avg_head_state[k] = torch.stack([cm.head.state_dict()[k] for cm in self.client_models]).mean(dim=0)
                self.server_model.set_head_parameters(avg_head_state)

            # 5. Compute Metrics for this Round
            avg_acc, worst_10_acc, global_acc, _ = self.evaluate_clients()

            total_round_data_mb = (download_mb_per_client * self.num_clients) + round_upload_mb
            self.cumulative_data_mb += total_round_data_mb

            # Compute Data Saved (%) vs Standard FedAvg
            fedavg_nominal_round_mb = (full_model_mb * 2.0) * self.num_clients
            fedavg_cumulative_mb = fedavg_nominal_round_mb * r
            saved_pct = max(0.0, (1.0 - (self.cumulative_data_mb / fedavg_cumulative_mb)) * 100.0)

            # Record in history
            self.history["round"].append(r)
            self.history["avg_accuracy"].append(round(avg_acc, 2))
            self.history["worst_10_accuracy"].append(round(worst_10_acc, 2))
            self.history["global_accuracy"].append(round(global_acc, 2))
            self.history["data_download_mb"].append(round(download_mb_per_client * self.num_clients, 3))
            self.history["data_upload_mb"].append(round(round_upload_mb, 3))
            self.history["total_data_mb"].append(round(self.cumulative_data_mb, 2))
            self.history["data_saved_pct"].append(round(saved_pct, 2))
            self.history["simulated_time_s"].append(round(round_max_transfer_time, 2))

            round_summary = {
                "round": r,
                "avg_acc": round(avg_acc, 2),
                "worst_10_acc": round(worst_10_acc, 2),
                "global_acc": round(global_acc, 2),
                "data_saved_pct": round(saved_pct, 1),
                "comm_time_s": round(round_max_transfer_time, 2)
            }

            if status_callback:
                status_callback(r, round_summary)

        return self.history
