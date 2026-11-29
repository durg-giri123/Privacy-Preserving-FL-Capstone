import numpy as np
import torch

class StochasticQuantizer8Bit:
    """
    Implements 8-bit stochastic quantization (QSGD style) as described in Section V-E:
    Maps 32-bit floating point numbers to 8-bit integers (-128 to 127) using randomized rounding
    such that the expected value equals the true unquantized value: E[Q(x)] = x.
    """
    def __init__(self, num_bits=8):
        self.num_bits = num_bits
        self.levels = 2 ** (num_bits - 1) - 1  # 127 levels for signed 8-bit

    def quantize(self, tensor):
        """
        Compresses tensor to 8-bit integers + scalar scale factor.
        """
        max_val = torch.max(torch.abs(tensor)).item()
        if max_val == 0.0:
            return torch.zeros_like(tensor, dtype=torch.int8), 0.0
        
        # Scale to [-levels, levels]
        scaled = (tensor / max_val) * self.levels
        
        # Stochastic rounding: floor + bernoulli(fractional_part)
        floor_val = torch.floor(scaled)
        prob = scaled - floor_val
        rand_draw = torch.rand_like(scaled)
        quantized = floor_val + (rand_draw < prob).float()
        
        # Clip to signed 8-bit range
        quantized = torch.clamp(quantized, -self.levels, self.levels).to(torch.int8)
        return quantized, max_val

    def dequantize(self, quantized_tensor, scale_val):
        """
        Reconstructs 32-bit floating point values from 8-bit values and scale factor.
        """
        if scale_val == 0.0:
            return torch.zeros_like(quantized_tensor, dtype=torch.float32)
        return (quantized_tensor.to(torch.float32) / self.levels) * scale_val

class BandwidthTierManager:
    """
    Manages client upload speeds, bandwidth tiers, and active entry masks (Section V-C & V-D):
    - Tier 1 (1 Mbps rural clinic): 5% entries
    - Tier 2 (5 Mbps mobile device): 10% entries
    - Tier 3 (20 Mbps hospital): 20% entries
    
    The server builds ONE shared list of entries:
    - 90% largest magnitude from previous global update
    - 10% randomly selected exploration entries
    """
    TIERS = {
        1: {"name": "Tier 1 (Rural Clinic)", "speed_mbps": 1.0, "ratio": 0.05},
        2: {"name": "Tier 2 (Mobile Device)", "speed_mbps": 5.0, "ratio": 0.10},
        3: {"name": "Tier 3 (City Hospital)", "speed_mbps": 20.0, "ratio": 0.20}
    }

    def __init__(self, num_clients=10, seed=42):
        np.random.seed(seed)
        # Assign clients to tiers (e.g. realistic distribution: 40% Tier 1, 40% Tier 2, 20% Tier 3)
        self.client_tiers = np.random.choice([1, 2, 3], size=num_clients, p=[0.4, 0.4, 0.2])
        self.quantizer = StochasticQuantizer8Bit(num_bits=8)

    def get_client_tier(self, client_id):
        return int(self.client_tiers[client_id])

    def generate_server_entry_labels(self, prev_global_update_vec):
        """
        Server analyzes previous global update vector of length P:
        Assigns labels 1 (top 5%), 2 (next 5%), 3 (next 10%), or 0 (none).
        90% of slots per tier chosen by magnitude, 10% chosen uniformly at random.
        """
        num_params = len(prev_global_update_vec)
        magnitudes = torch.abs(prev_global_update_vec).cpu().numpy()
        
        # Sort indices by magnitude descending
        sorted_indices = np.argsort(-magnitudes)
        
        labels = np.zeros(num_params, dtype=np.uint8)
        
        # Tier 1 slots: 5% of P
        k1 = int(0.05 * num_params)
        k1_mag = int(0.9 * k1)
        k1_rand = k1 - k1_mag
        tier1_indices = list(sorted_indices[:k1_mag])
        remaining_pool = list(sorted_indices[k1_mag:])
        rand_t1 = list(np.random.choice(remaining_pool, size=k1_rand, replace=False))
        tier1_indices.extend(rand_t1)
        labels[tier1_indices] = 1
        
        # Tier 2 additional slots: next 5% of P (total 10%)
        k2 = int(0.05 * num_params)
        k2_mag = int(0.9 * k2)
        k2_rand = k2 - k2_mag
        # remove already used
        remaining_sorted = [idx for idx in sorted_indices if labels[idx] == 0]
        tier2_indices = list(remaining_sorted[:k2_mag])
        remaining_pool = [idx for idx in remaining_sorted if idx not in tier2_indices]
        rand_t2 = list(np.random.choice(remaining_pool, size=k2_rand, replace=False))
        tier2_indices.extend(rand_t2)
        labels[tier2_indices] = 2
        
        # Tier 3 additional slots: next 10% of P (total 20%)
        k3 = int(0.10 * num_params)
        k3_mag = int(0.9 * k3)
        k3_rand = k3 - k3_mag
        remaining_sorted = [idx for idx in sorted_indices if labels[idx] == 0]
        tier3_indices = list(remaining_sorted[:k3_mag])
        remaining_pool = [idx for idx in remaining_sorted if idx not in tier3_indices]
        rand_t3 = list(np.random.choice(remaining_pool, size=k3_rand, replace=False))
        tier3_indices.extend(rand_t3)
        labels[tier3_indices] = 3
        
        return torch.tensor(labels, dtype=torch.uint8)

class ClientErrorFeedbackBuffer:
    """
    Maintains client-side local leftovers (error feedback buffer):
    Leftovers e_{t+1} = e_t + delta_w - dequantize(Q(delta_w + e_t))
    Ensures unsent small gradients are delayed rather than discarded (Deep Gradient Compression style).
    """
    def __init__(self, num_params):
        self.num_params = num_params
        self.buffer = torch.zeros(num_params, dtype=torch.float32)
        self.quantizer = StochasticQuantizer8Bit(num_bits=8)

    def process_and_compress(self, delta_w, client_tier, server_labels, clipping_norm=None):
        """
        1. Accumulate update with previous leftovers: u = delta_w + buffer
        2. Apply clipping if Differential Privacy is active
        3. Filter allowed entries according to client tier
        4. Quantize allowed entries to 8-bit
        5. Update leftovers buffer for next round
        """
        # u = delta_w + leftovers
        accumulated = delta_w + self.buffer
        
        # Determine allowed indices based on client tier
        # Tier 1 sends labels == 1 (5%)
        # Tier 2 sends labels in {1, 2} (10%)
        # Tier 3 sends labels in {1, 2, 3} (20%)
        if client_tier == 1:
            allowed_mask = (server_labels == 1)
        elif client_tier == 2:
            allowed_mask = (server_labels == 1) | (server_labels == 2)
        else:
            allowed_mask = (server_labels == 1) | (server_labels == 2) | (server_labels == 3)
            
        # Optional clipping for Differential Privacy
        if clipping_norm is not None and clipping_norm > 0:
            norm = torch.norm(accumulated)
            if norm > clipping_norm:
                accumulated = accumulated * (clipping_norm / norm)
                
        # Extract allowed values
        sparse_values = accumulated.clone()
        sparse_values[~allowed_mask] = 0.0
        
        # 8-bit stochastic quantization
        quantized_values, scale = self.quantizer.quantize(sparse_values[allowed_mask])
        
        # Reconstruct transmission for buffer update
        dequantized_sparse = torch.zeros_like(accumulated)
        dequantized_sparse[allowed_mask] = self.quantizer.dequantize(quantized_values, scale)
        
        # Update leftovers: what wasn't transmitted stays in buffer
        self.buffer = accumulated - dequantized_sparse
        
        return dequantized_sparse, quantized_values, scale, allowed_mask
