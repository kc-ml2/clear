import torch
import torch.nn as nn

class GlobalColorConsistencyLoss(nn.Module):
    def __init__(self, num_bins=64):
        super().__init__()
        self.num_bins = num_bins

    def _compute_soft_histogram(self, values, bins, min_val=0.0, max_val=1.0, sigma=0.01):
        """Standard soft histogram function"""
        bin_centers = torch.linspace(min_val, max_val, bins, device=values.device)
        values = values.unsqueeze(1)
        bin_centers = bin_centers.unsqueeze(0)
        
        delta = values - bin_centers
        x = torch.exp(-0.5 * (delta / sigma) ** 2)
        
        hist = x.sum(dim=0)
        return hist / (hist.sum() + 1e-8)

    def _wasserstein_1d(self, p, q):
        cdf_p = torch.cumsum(p, dim=-1)
        cdf_q = torch.cumsum(q, dim=-1)
        return torch.sum(torch.abs(cdf_p - cdf_q))

    def forward(self, pred_img, target_img):
        """
        pred_img: (B, 3, H, W) - Normalized 0-1
        target_img: (B, 3, H, W) - Normalized 0-1
        """
        batch_size = pred_img.shape[0]
        total_loss = 0.0

        # Flatten entire images (B, 3, N_pixels)
        pred_flat = pred_img.view(batch_size, 3, -1)
        target_flat = target_img.view(batch_size, 3, -1)

        for b in range(batch_size):
            # Compute loss for R, G, and B channels globally
            channel_loss = 0.0
            for c in range(3):
                hist_p = self._compute_soft_histogram(pred_flat[b, c], self.num_bins)
                hist_t = self._compute_soft_histogram(target_flat[b, c], self.num_bins)
                channel_loss += self._wasserstein_1d(hist_p, hist_t)
            
            total_loss += channel_loss

        return total_loss / batch_size