# Author: Bingxin Ke
# Last modified: 2024-02-15


import pandas as pd
import torch
import numpy as np 
import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

try:  # optional: only needed by the (unused) CLIP polarity loss
    import clip  # pip install git+https://github.com/openai/CLIP.git
except ImportError:  # pragma: no cover - CLIP is not required by CLEAR
    clip = None

# Adapted from: https://github.com/victoresque/pytorch-template/blob/master/utils/util.py
class MetricTracker:
    def __init__(self, *keys, writer=None):
        self.writer = writer
        self._data = pd.DataFrame(index=keys, columns=["total", "counts", "average"])
        self.reset()

    def reset(self):
        for col in self._data.columns:
            self._data[col].values[:] = 0

    def update(self, key, value, n=1):
        if self.writer is not None:
            self.writer.add_scalar(key, value)
        self._data.loc[key, "total"] += value * n
        self._data.loc[key, "counts"] += n
        self._data.loc[key, "average"] = self._data.total[key] / self._data.counts[key]

    def avg(self, key):
        return self._data.average[key]

    def result(self):
        return dict(self._data.average)


def abs_relative_difference(output, target, valid_mask=None):
    actual_output = output
    actual_target = target
    abs_relative_diff = torch.abs(actual_output - actual_target) / actual_target
    if valid_mask is not None:
        abs_relative_diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    abs_relative_diff = torch.sum(abs_relative_diff, (-1, -2)) / n
    return abs_relative_diff.mean()


def squared_relative_difference(output, target, valid_mask=None):
    actual_output = output
    actual_target = target
    square_relative_diff = (
        torch.pow(torch.abs(actual_output - actual_target), 2) / actual_target
    )
    if valid_mask is not None:
        square_relative_diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    square_relative_diff = torch.sum(square_relative_diff, (-1, -2)) / n
    return square_relative_diff.mean()

def mae_linear(output, target, valid_mask=None):
    actual_output = output
    actual_target = target
    diff = actual_output - actual_target
    if valid_mask is not None:
        diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    abs_diff = torch.abs(diff)
    mae = torch.sum(abs_diff, (-1, -2)) / n
    return mae.mean()


def rmse_linear(output, target, valid_mask=None):
    actual_output = output
    actual_target = target
    diff = actual_output - actual_target
    if valid_mask is not None:
        diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    diff2 = torch.pow(diff, 2)
    mse = torch.sum(diff2, (-1, -2)) / n
    rmse = torch.sqrt(mse)
    return rmse.mean()


def rmse_log(output, target, valid_mask=None):
    diff = torch.log(output) - torch.log(target)
    if valid_mask is not None:
        diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    diff2 = torch.pow(diff, 2)
    mse = torch.sum(diff2, (-1, -2)) / n  # [B]
    rmse = torch.sqrt(mse)
    return rmse.mean()


def log10(output, target, valid_mask=None):
    if valid_mask is not None:
        diff = torch.abs(
            torch.log10(output[valid_mask]) - torch.log10(target[valid_mask])
        )
    else:
        diff = torch.abs(torch.log10(output) - torch.log10(target))
    return diff.mean()


# adapt from: https://github.com/imran3180/depth-map-prediction/blob/master/main.py
def threshold_percentage(output, target, threshold_val, valid_mask=None):
    d1 = output / target
    d2 = target / output
    max_d1_d2 = torch.max(d1, d2)
    zero = torch.zeros(*output.shape)
    one = torch.ones(*output.shape)
    bit_mat = torch.where(max_d1_d2.cpu() < threshold_val, one, zero)
    if valid_mask is not None:
        bit_mat[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    count_mat = torch.sum(bit_mat, (-1, -2))
    threshold_mat = count_mat / n.cpu()
    return threshold_mat.mean()


def delta1_acc(pred, gt, valid_mask):
    return threshold_percentage(pred, gt, 1.25, valid_mask)


def delta2_acc(pred, gt, valid_mask):
    return threshold_percentage(pred, gt, 1.25**2, valid_mask)


def delta3_acc(pred, gt, valid_mask):
    return threshold_percentage(pred, gt, 1.25**3, valid_mask)


def i_rmse(output, target, valid_mask=None):
    output_inv = 1.0 / output
    target_inv = 1.0 / target
    diff = output_inv - target_inv
    if valid_mask is not None:
        diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = output.shape[-1] * output.shape[-2]
    diff2 = torch.pow(diff, 2)
    mse = torch.sum(diff2, (-1, -2)) / n  # [B]
    rmse = torch.sqrt(mse)
    return rmse.mean()


def silog_rmse(depth_pred, depth_gt, valid_mask=None):
    diff = torch.log(depth_pred) - torch.log(depth_gt)
    if valid_mask is not None:
        diff[~valid_mask] = 0
        n = valid_mask.sum((-1, -2))
    else:
        n = depth_gt.shape[-2] * depth_gt.shape[-1]

    diff2 = torch.pow(diff, 2)

    first_term = torch.sum(diff2, (-1, -2)) / n
    second_term = torch.pow(torch.sum(diff, (-1, -2)), 2) / (n**2)
    loss = torch.sqrt(torch.mean(first_term - second_term)) * 100
    return loss

lpips_fn = lpips.LPIPS(net='alex').to("cuda")


def psnr(output, target, valid_mask=None):
    return peak_signal_noise_ratio(target, output)

def ssim(output, target, valid_mask=None):
    return structural_similarity(target, output)

def lpips_loss(output, target, valid_mask=None):
    return lpips_fn(target * 2.0 -1.0, output * 2.0 - 1.0)

def peak_signal_noise_ratio(image_true, image_test, dmin=0, dmax=1):
    """ Assert image in [0,1] """
    assert image_test.shape == image_true.shape
    assert image_test.dtype == image_true.dtype

    true_min, true_max = image_true.min(), image_true.max()
    if true_max > dmax or true_min < dmin:
        raise ValueError(
            "im_true has intensity values outside the range expected for "
            "its data type.  Please manually specify the data_range")
    if true_min >= 0:
        data_range = dmax
    else:
        data_range = dmax - dmin

    err = (image_true - image_test)**2
    if isinstance(image_true, np.ndarray):
        psnr = 10 * np.log10((data_range ** 2) / err.mean())
    else:
        psnr = 10 * torch.log10((data_range ** 2) / err.mean())
    return psnr

def rgb2qgray(img: torch.Tensor):
    """ Input float tensor with shape b,3,h,w and range [0,1] 
        Return uint8 tensor with shape b,1,h,w and range [0,255] """
    b, _, h, w = img.shape
    img = img.reshape((3, h * w))
    coefficient = torch.tensor(
        [[0.2989, 0.5870, 0.1140]], dtype=img.dtype, device=img.device)
    img = coefficient @ img
    img = img.reshape((b, 1, h, w))
    img = (img * 255
           ).type(torch.uint8)
    return img


def structural_similarity(im1, im2, K1=0.01, K2=0.03, win_size=7, R=255):
    im1, im2 = (rgb2qgray(x).type(torch.float32) for x in (im1, im2))
    numel = win_size**2
    kernel = torch.ones((1, 1, win_size, win_size), dtype=im1.dtype,
                        device=im1.device) / numel
    cov_norm = numel / (numel - 1)

    ux, uy = (torch.conv2d(x, kernel) for x in (im1, im2))
    uxx, uyy = (torch.conv2d(x**2, kernel) for x in (im1, im2))
    uxy = torch.conv2d(im1 * im2, kernel)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)
    C1 = (K1 * R) ** 2
    C2 = (K2 * R) ** 2
    A1, A2, B1, B2 = ((2 * ux * uy + C1,
                       2 * vxy + C2,
                       ux ** 2 + uy ** 2 + C1,
                       vx + vy + C2))
    D = B1 * B2
    S = (A1 * A2) / D
    ssim = S.mean()
    return ssim


# ==========================================
# 1. Gradient Exclusion Loss
# ==========================================
class ExclusionLoss(nn.Module):
    def __init__(self, level=3):
        super().__init__()
        self.level = level
        self.avg_pool = nn.AvgPool2d(2, stride=2)

    def get_gradients(self, img):
        grad_x = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        grad_y = torch.abs(img[:, :, :-1, :] - img[:, :, 1:])
        return grad_x, grad_y

    def forward(self, img1, img2):
        # Normalize to 0-1 if inputs are -1 to 1
        if img1.min() < 0:
            img1 = (img1 + 1) / 2
            img2 = (img2 + 1) / 2
            
        grad_x_loss, grad_y_loss = 0, 0
        
        # Multi-scale exclusion
        for i in range(self.level):
            grad_x1, grad_y1 = self.get_gradients(img1)
            grad_x2, grad_y2 = self.get_gradients(img2)
            
            # Exclusion: gradients shouldn't overlap
            # We use tanh to saturate high gradients to 1, focusing on edge existence
            alpha = 2.0 # Sharpness factor
            grad_x_loss += torch.mean(torch.mul(torch.tanh(alpha * grad_x1), torch.tanh(alpha * grad_x2)))
            grad_y_loss += torch.mean(torch.mul(torch.tanh(alpha * grad_y1), torch.tanh(alpha * grad_y2)))
            
            img1 = self.avg_pool(img1)
            img2 = self.avg_pool(img2)
            
        return grad_x_loss + grad_y_loss

# ==========================================
# 2. Depth Consistency Loss
# ==========================================
class DepthConsistencyLoss(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        print("Loading Depth Anything (Small) for Geometric Anchoring...")
        # We use the 'small' model to save VRAM during training
        self.processor = AutoImageProcessor.from_pretrained("LiheYoung/depth-anything-small-hf")
        self.depth_model = AutoModelForDepthEstimation.from_pretrained("LiheYoung/depth-anything-small-hf").to(device).eval()
        
        # Freeze depth model
        for param in self.depth_model.parameters():
            param.requires_grad = False
            
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, pred_in, gt_in):
        """
        pred_in: Predicted Transmission (B, 3, H, W) [0, 1]
        gt_in: Ground Truth Transmission (B, 3, H, W) [0, 1]
        """
        # 1. Preprocess: Denormalize [-1,1] ->  -> ImageNet Norm
        if pred_in.min() < 0:
            pred_in = (pred_in + 1.0) / 2.0
            gt_in = (gt_in + 1.0) / 2.0
        
        # Check size constraints (DepthAnything prefers multiples of 14)
        # Use smaller resolution to save memory: 224x224 instead of 518x518
        target_size = (224, 224) 
        pred_in_res = F.interpolate(pred_in, size=target_size, mode='bilinear', align_corners=False)
        gt_in_res = F.interpolate(gt_in, size=target_size, mode='bilinear', align_corners=False)
        
        # Apply normalization manually
        pred_norm = self.normalize(pred_in_res)
        gt_norm = self.normalize(gt_in_res)

        # 2. Estimate Depth - wrap both in no_grad to save memory
        # We only need the features, not gradients through the depth model
        with torch.no_grad():
            gt_depth = self.depth_model(gt_norm).predicted_depth
        pred_depth = self.depth_model(pred_norm).predicted_depth
        
        # 3. Normalize Depths (Scale Invariant Loss)
        # Since depth is relative, we normalize both maps to 0-1 per image
        def norm_d(d):
            d_min = d.amin(dim=(1,2), keepdim=True)
            d_max = d.amax(dim=(1,2), keepdim=True)
            return (d - d_min) / (d_max - d_min + 1e-6)
        
        # Detach to ensure no gradients flow through depth model
        return F.l1_loss(norm_d(pred_depth), norm_d(gt_depth))

# ==========================================
# 3. CLIP Semantic Polarity Loss
# ==========================================
class CLIPPolarityLoss(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        print("Loading CLIP for Semantic Anchoring...")
        self.model, _ = clip.load("ViT-B/32", device=device)
        self.model.eval()
        
        # Define the Semantic Poles
        # Positive: What Transmission should look like
        self.t_prompts = ["a clear photo", "high quality image", "clean view", "background scene"]
        # Negative: What Reflection should look like
        self.r_prompts = ["reflection artifacts", "glass glare", "ghosting image", "blurry noise"]
        
        self.device = device
        
        with torch.no_grad():
            self.t_emb = self.encode_text(self.t_prompts)
            self.r_emb = self.encode_text(self.r_prompts)
            
        self.clip_norm = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), 
                                              (0.26862954, 0.26130258, 0.27577711))

    def encode_text(self, prompts):
        toks = clip.tokenize(prompts).to(self.device)
        embs = self.model.encode_text(toks)
        return embs / embs.norm(dim=-1, keepdim=True)

    def forward(self, pred_t, pred_r):
        """
        pred_t, pred_r: Images [-1, 1]
        """
        # 1. Preprocess
        if pred_t.min() >= 0:
            pred_t = pred_t * 2.0 - 1.0
            pred_r = pred_r * 2.0 - 1.0
        pred_t = F.interpolate(pred_t, size=(224, 224), mode='bilinear')
        pred_r = F.interpolate(pred_r, size=(224, 224), mode='bilinear')
        
        t_in = self.clip_norm((pred_t + 1) / 2)
        r_in = self.clip_norm((pred_r + 1) / 2)
        
        # 2. Encode Images
        img_t_emb = self.model.encode_image(t_in)
        img_t_emb = img_t_emb / img_t_emb.norm(dim=-1, keepdim=True)
        
        img_r_emb = self.model.encode_image(r_in)
        img_r_emb = img_r_emb / img_r_emb.norm(dim=-1, keepdim=True)
        
        # 3. Calculate Polarity Score
        # T should be close to "clean photo" (Maximize Cosine Sim -> Minimize 1 - Sim)
        # We take mean across all prompts
        loss_t_pos = 1.0 - torch.mean(torch.matmul(img_t_emb, self.t_emb.t()))
        
        # R should be close to "reflection" 
        loss_r_pos = 1.0 - torch.mean(torch.matmul(img_r_emb, self.r_emb.t()))
        
        # Optional: Cross repulsion (T should NOT look like reflection)
        loss_t_neg = torch.mean(torch.matmul(img_t_emb, self.r_emb.t())) # Minimize similarity
        
        return loss_t_pos + loss_r_pos + 0.5 * loss_t_neg

# ==========================================
# 4. The Main Composite Loss (Model C)
# ==========================================
class ModelCLossv1(nn.Module):
    def __init__(self, device='cuda', lambda_excl=0.1, lambda_depth=0.05, lambda_clip=0.01, 
                 use_depth=True, use_clip=True):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.excl = ExclusionLoss().to(device)
        
        # Optional: disable expensive losses to save memory
        self.use_depth = use_depth and lambda_depth > 0
        self.use_clip = use_clip and lambda_clip > 0
        
        if self.use_depth:
            self.depth = DepthConsistencyLoss(device=device)
        if self.use_clip:
            self.clip = CLIPPolarityLoss(device=device)
        
        # Weights (Tuned for stability)
        self.lambda_excl = lambda_excl
        self.lambda_depth = lambda_depth
        self.lambda_clip = lambda_clip

    def forward(self, pred_t, pred_r, pred_w, gt_t, input_img):
        """
        Inputs:
            pred_t:    Predicted Transmission [0, 1]
            input_img: Original Input (T+R) [0, 1]
            gt_t:      Ground Truth Transmission [0, 1]
        """
        # 1. Derive Reflection
        # Assuming additive model: I = T + R  => R = I - T
        # We must clamp to valid range [-1, 1]
        # pred_r = torch.clamp(input_img - pred_t, -1, 1)
        # gt_r = torch.clamp(input_img - gt_t, -1, 1) # If you don't have explicit GT_R
        
        # 2. Reconstruction Loss
        loss_recon = self.l1(pred_t, gt_t)

        # 2.1 Reconstruction Loss with input image
        recon_img = pred_t * (1 - pred_w) + pred_r * pred_w
        loss_recon += self.l1(recon_img, input_img) * 0.5
        
        # 3. Exclusion Loss (Gradient Separation)
        # Prevents R features from leaking into T
        loss_excl = self.excl(pred_t, pred_r)
        
        # 4. Depth Consistency (Geometric Anchor) - optional for memory savings
        if self.use_depth:
            loss_depth = self.depth(pred_t, gt_t)
        else:
            loss_depth = torch.tensor(0.0, device=pred_t.device)
        
        # 5. CLIP Polarity (Semantic Anchor) - optional for memory savings
        if self.use_clip:
            loss_clip = self.clip(pred_t, pred_r)
        else:
            loss_clip = torch.tensor(0.0, device=pred_t.device)
        
        # 6. Total
        total_loss = (
            loss_recon + 
            self.lambda_excl * loss_excl + 
            self.lambda_depth * loss_depth + 
            self.lambda_clip * loss_clip
        )
        print(f"Losses => Recon: {loss_recon.item():.4f}, Excl: {loss_excl.item():.4f}, Depth: {loss_depth.item():.4f}, CLIP: {loss_clip.item():.4f}")
        return total_loss, {
            "recon": loss_recon.item(),
            "excl": loss_excl.item(),
            "depth": loss_depth.item(),
            "clip": loss_clip.item()
        }

# ==========================================
# 1. Perceptual Loss (VGG19) - NEW
#    Fixes: "Washed out" colors and structural artifacts
# ==========================================
from torchvision.models import vgg19

class PerceptualLoss(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        # Load VGG19 features, freeze them
        vgg = vgg19(weights='DEFAULT').features.to(device).eval()
        for p in vgg.parameters():
            p.requires_grad = False
            
        # We grab features at different depths (Relu1_1, Relu2_1, Relu3_1...)
        self.slices = nn.ModuleList([
            nn.Sequential(*list(vgg.children())[:2]),
            nn.Sequential(*list(vgg.children())[2:7]),
            nn.Sequential(*list(vgg.children())[7:12])
        ])
        
        # ImageNet Normalization (VGG expects this)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def forward(self, pred, gt):
        # Resize to VGG input size if too small
        if pred.shape[-1] < 224:
            pred = F.interpolate(pred, size=(224, 224), mode='bilinear', align_corners=False)
            gt = F.interpolate(gt, size=(224, 224), mode='bilinear', align_corners=False)
            
        # Normalize
        pred = (pred - self.mean) / self.std
        gt = (gt - self.mean) / self.std
        
        loss = 0.0
        for block in self.slices:
            pred = block(pred)
            gt = block(gt)
            loss += F.l1_loss(pred, gt)
            
        return loss

# ==========================================
# 2. Gradient Penalty (Smoothness) - NEW
#    Fixes: Sharp object edges appearing in Reflection layer
# ==========================================
class GradientPenaltyLoss(nn.Module):
    def forward(self, img):
        # Calculate gradients
        grad_x = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        grad_y = torch.abs(img[:, :, :-1, :] - img[:, :, 1:])
        
        # We penalize the MEAN gradient.
        # This encourages the image to be smooth (low frequency)
        return torch.mean(grad_x) + torch.mean(grad_y)

# ==========================================
# 3. Exclusion Loss (Optimized from before)
# ==========================================
class ExclusionLoss(nn.Module):
    def __init__(self, level=3):
        super().__init__()
        self.level = level
        self.avg_pool = nn.AvgPool2d(2, stride=2)

    def get_gradients(self, img):
        grad_x = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        grad_y = torch.abs(img[:, :, :-1, :] - img[:, :, 1:])
        return grad_x, grad_y

    def forward(self, img1, img2):
        grad_x_loss, grad_y_loss = 0, 0
        for i in range(self.level):
            grad_x1, grad_y1 = self.get_gradients(img1)
            grad_x2, grad_y2 = self.get_gradients(img2)
            alpha = 2.0 
            grad_x_loss += torch.mean(torch.mul(torch.tanh(alpha * grad_x1), torch.tanh(alpha * grad_x2)))
            grad_y_loss += torch.mean(torch.mul(torch.tanh(alpha * grad_y1), torch.tanh(alpha * grad_y2)))
            img1 = self.avg_pool(img1)
            img2 = self.avg_pool(img2)
        return grad_x_loss + grad_y_loss

# ==========================================
# 4. The Final ModelCLoss
# ==========================================
class ModelCLoss(nn.Module):
    def __init__(self, device='cuda', 
                 lambda_excl=0.1, lambda_depth=0.05, lambda_clip=0.01):
        super().__init__()
        self.device = device
        
        # --- Basic Losses ---
        self.l1 = nn.L1Loss()
        
        # --- Structural Losses ---
        self.perceptual = PerceptualLoss(device=device)
        self.excl = ExclusionLoss().to(device)
        self.grad_penalty = GradientPenaltyLoss().to(device)
        
        # --- Semantic/Geometric Anchors (Optional) ---
        # (Assuming you have the classes from the previous step if you want these)
        # self.depth_loss_fn = DepthConsistencyLoss(device) if lambda_depth > 0 else None
        # self.clip_loss_fn = CLIPPolarityLoss(device) if lambda_clip > 0 else None
        
        # --- Weights ---
        self.w_excl = lambda_excl
        self.w_depth = lambda_depth
        self.w_clip = lambda_clip

    def forward(self, pred_t, pred_r, pred_w, gt_t, input_img):
        """
        Input assumption: All tensors in [0, 1] range.
        """

        # 2. Perceptual Loss (VGG)
        # Weight = 0.1 is standard. This fixes the "pink/washed out" look.
        loss_vgg = self.perceptual(pred_t, gt_t) * 0.1
        
        # 3. Exclusion Loss (Gradient Separation)
        # Weight boosted by 5x (as discussed) to stop T features leaking into R
        loss_excl = self.excl(pred_t, pred_r) * self.w_excl * 5.0
        
        # 4. Smoothness Penalty on Reflection
        # Penalizes R for having too many sharp edges
        loss_smooth_r = self.grad_penalty(pred_r) * 0.05


        # Total Loss
        total = (
            loss_vgg +
            loss_excl + 
            loss_smooth_r
        )
        
        return total, {
            "vgg": loss_vgg.item(),
            "excl": loss_excl.item(),
            "smooth_r": loss_smooth_r.item(),
            "total": total.item()
        }