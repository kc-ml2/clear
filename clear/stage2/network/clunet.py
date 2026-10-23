from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from .myvae import Encoder, Decoder
import copy
import json
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution, DecoderOutput
from diffusers.utils import BaseOutput
from pytorch_wavelets import DWTForward, DWTInverse # Requirement: pip install pytorch-wavelets
from .generic_refiner import build_generic_skip_refiner


"""
this version is modified based on the original CLUNet in stage2/network/CLUNet_mod.py
The modifications include:
1. Add the latent learner
2. return it to compute the loss
"""
# ==========================================
# 1. Helper Modules (HSFGM, CFLM, Adapter)
# ==========================================
class ProxyFeatureExtractor(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)

class ReliabilityAdapter(nn.Module):
    """
    Projects the Phase 1 'predicted_RM' latent into a spatial reliability map (0-1).
    """
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_channels, 32, kernel_size=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, latent_rm, target_shape):
        # Project to probability (B, 1, h, w)
        prob = self.net(latent_rm)
        # Resize to match skip connection resolution
        reliability = F.interpolate(prob, size=target_shape, mode='bilinear', align_corners=False)
        # Invert: High Reflection -> Low Reliability
        return 1.0 - reliability

# class HSFGM(nn.Module):
#     """
#     Hybrid Spatial-Frequency Gating Mechanism.
#     Gates high-frequency texture in skip connections based on reliability.
#     """
#     def __init__(self, channels):
#         super().__init__()
#         self.dwt = DWTForward(J=1, mode='zero', wave='haar')
#         self.idwt = DWTInverse(mode='zero', wave='haar')
#         self.rel_down = nn.Sequential(
#             nn.AdaptiveAvgPool2d(Yl.shape[2:]),  # exact spatial size
#             nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         )
        
#     def forward(self, x, reliability_map):
#         # 1. Wavelet Decomp: LL (Structure), Yh (Texture)
#         Yl, Yh = self.dwt(x) 
        
#         # 2. Downsample Reliability to Wavelet Domain
#         # Use Nearest to keep sharp boundaries of reflection/reliability
#         # rel_down = F.interpolate(reliability_map, size=Yl.shape[2:], mode='nearest')
#         rel_down = self.rel_down(reliability_map)
#         gate = rel_down.unsqueeze(2) # Broadcast to (B, 1, 1, H, W)
        
#         # 3. Gate High Frequencies
#         # Yh is a list of tensors [LH, HL, HH]
#         Yh_gated = [yh * gate for yh in Yh]
        
#         # 4. Reconstruct
#         return self.idwt((Yl, Yh_gated))
class HSFGM(nn.Module):
    """
    Hybrid Spatial-Frequency Gating Mechanism.
    Gates high-frequency texture in skip connections based on reliability.
    """
    def __init__(self, channels):
        super().__init__()
        self.dwt = DWTForward(J=1, mode='zero', wave='haar')
        self.idwt = DWTInverse(mode='zero', wave='haar')
        
    def forward(self, x, reliability_map):
        # 1. Wavelet Decomp: LL (Structure), Yh (Texture)
        Yl, Yh = self.dwt(x) 
        
        # 2. Downsample Reliability to Wavelet Domain
        # Use Nearest to keep sharp boundaries of reflection/reliability
        rel_down = F.interpolate(reliability_map, size=Yl.shape[2:], mode='nearest')
        gate = rel_down.unsqueeze(2) # Broadcast to (B, 1, 1, H, W)
        
        # 3. Gate High Frequencies
        # Yh is a list of tensors [LH, HL, HH]
        Yh_gated = [yh * gate for yh in Yh]
        
        # 4. Reconstruct
        return self.idwt((Yl, Yh_gated))

class MaskedCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, ref):
        """
        x: Decoder features (Query)
        ref: Encoder features (Key/Value)
        No mask input needed.
        """
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        # Calculate Key/Value from the Reference Feature Map
        kv = self.kv(ref).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        # Standard Attention: Q * K^T
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)
    
class CFLM(nn.Module):
    """
    Color Feature Linear Modulation.
    Anchors decoder generation (Query) to encoder features (Key/Value) 
    using SAM masks to prevent color bleeding.
    """
    def __init__(self, query_dim, key_dim):
        super().__init__()
        # Projections to common attention dimension
        self.q_proj = nn.Linear(query_dim, key_dim) 
        self.k_proj = nn.Linear(query_dim, key_dim)
        self.norm = nn.LayerNorm(key_dim)
        self.attn = MaskedCrossAttention(key_dim)
        self.out_proj = nn.Linear(key_dim, query_dim) # Project back to query dim

    def forward(self, x_query, x_key):
        b, c_q, h, w = x_query.shape

        # 2. Flatten
        x_flat = x_query.flatten(2).transpose(1, 2) # (B, N, C_q)
        k_flat = x_key.flatten(2).transpose(1, 2)   # (B, N, C_k)
        
        # 3. Attention
        # Project Query to Key dimension for interaction
        q_emb = self.q_proj(x_flat) 
        k_flat = self.k_proj(k_flat)
        attn_out = self.attn(self.norm(q_emb), self.norm(k_flat))
        
        # 4. Residual + Project back
        # We add the color correction to the original query projection
        out = self.out_proj(attn_out) + x_flat
        
        return out.transpose(1, 2).reshape(b, c_q, h, w)

# ==========================================
# 2. Main Architecture
# ==========================================

class AutoencoderKLOutput(BaseOutput):
    latent_dist: "DiagonalGaussianDistribution"
    composite_latents: list = None

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module

class ZeroConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = zero_module(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
    def forward(self, x):
        return self.conv(x)

class CrossLatentUNet(nn.Module):
    def __init__(self, skip_connection=True, mid_control=False, residual=False, config_path="", refiner_type="hfam"):
        super(CrossLatentUNet, self).__init__()

        with open(config_path) as f:
            config = json.load(f)

        self.scale = 0.18215
        
        # VAE Components
        self.quant_conv = nn.Conv2d(2 * config["latent_channels"], 2 * config["latent_channels"], 1)
        self.post_quant_conv = nn.Conv2d(config["latent_channels"], config["latent_channels"], 1) 
        self.Decoder = Decoder(in_channels=config["latent_channels"],
            out_channels=config["out_channels"],
            up_block_types=config["up_block_types"],
            block_out_channels=config["block_out_channels"],
            layers_per_block=config["layers_per_block"],
            act_fn=config["act_fn"])
        self.Encoder = Encoder(in_channels=config["in_channels"],
            out_channels=config["latent_channels"],
            down_block_types=config["down_block_types"],
            block_out_channels=config["block_out_channels"],
            layers_per_block=config["layers_per_block"],
            act_fn=config["act_fn"],
            double_z=True,) 
            
        self.residual = residual
        self.skip_connection = skip_connection
        self.mid_control = mid_control
        self.dtype = torch.float32
        if refiner_type not in {"hfam", "generic"}:
            raise ValueError(f"Unknown refiner_type: {refiner_type}")
        self.refiner_type = refiner_type

        # --- ReflectDiff-Zero Modules ---
        
        # 1. Reliability Adapter (Input: 4ch latent -> Output: 1ch map)
        self.reliability_adapter = ReliabilityAdapter(latent_channels=4)

        # 2. HS-FGM Modules (placed before ZeroConvs)
        # They take the *input* channels of the ZeroConv
        self.hsfgm_0 = HSFGM(channels=128)
        self.hsfgm_1 = HSFGM(channels=128)
        self.hsfgm_2 = HSFGM(channels=256)
        self.hsfgm_3 = HSFGM(channels=512)

        # 3. Zero Convs (Original Logic maintained)
        self.zero_conv_0 = ZeroConv(128, 256) 
        self.zero_conv_1 = ZeroConv(128, 512) 
        self.zero_conv_2 = ZeroConv(256, 512) 
        self.zero_conv_3 = ZeroConv(512, 512) 

        # 4. CFLM (Color Anchoring)
        # Applied to the bottleneck. 
        # Query: Denoised Latent (4ch), Key: Encoder Bottleneck (512ch)
        # self.cflm = CFLM(query_dim=4, key_dim=512)
        # self.cflm = Color_Attention(dim=16, num_heads=4)
        if self.refiner_type == "hfam":
            self.cflm1 = HCCM(channels=128)
            self.cflm2 = HCCM(channels=256)
            self.cflm3 = HCCM(channels=512)
        else:
            self.cflm1 = build_generic_skip_refiner(channels=128)
            self.cflm2 = build_generic_skip_refiner(channels=256)
            self.cflm3 = build_generic_skip_refiner(channels=512)
        # self.feature_extractor1 = ProxyFeatureExtractor(in_channels=4, out_channels=128)
        # self.feature_extractor2 = ProxyFeatureExtractor(in_channels=4, out_channels=256)
        # self.feature_extractor3 = ProxyFeatureExtractor(in_channels=4, out_channels=512)
        # self.feature_compressor1 = ProxyFeatureExtractor(in_channels=16, out_channels=4)
        # self.feature_compressor2 = ProxyFeatureExtractor(in_channels=64, out_channels=4)

        if self.mid_control:
            self.zero_conv_4 = ZeroConv(8, 4) 

    def load_vae(self, autoencoder, encoder_only=False):
        print("load encoder and decoder from autoencoder")
        self.quant_conv.load_state_dict(copy.deepcopy(autoencoder.quant_conv.state_dict()), strict=True)
        self.post_quant_conv.load_state_dict(copy.deepcopy(autoencoder.post_quant_conv.state_dict()), strict=True)
        self.Encoder.load_state_dict(copy.deepcopy(autoencoder.encoder.state_dict()), strict=True)
        if not encoder_only:
            self.Decoder.load_state_dict(copy.deepcopy(autoencoder.decoder.state_dict()), strict=True)
        
    def encode(self, x, skip_connection=False, return_dict=True):
        out = self.Encoder(x, skip_connection=skip_connection, mid_control=skip_connection)
        if skip_connection:
            enc = out[-1]
            denoised_latents = out[:-1]
        else:
            enc = out
        if self.quant_conv is not None:
            enc = self.quant_conv(enc)
        posterior = DiagonalGaussianDistribution(enc)
        if not skip_connection:
            if not return_dict:
                return (posterior, )
            else:
                return AutoencoderKLOutput(latent_dist=posterior)
        else:
            return AutoencoderKLOutput(latent_dist=posterior, denoised_latents=denoised_latents)

    def pass_zero_conv_legacy(self, composite_latents, predicted_RM=None):
        """
        Applies HSFGM gating (if predicted_RM is provided) and ZeroConvs to the skip connections.
        Matches the logic in the forward() method.
        """
        if predicted_RM is not None:
            # 1. Apply Reliability Adapter + HSFGM + ZeroConv for each scale
            
            # Scale 0: 128 channels
            rel_map_0 = self.reliability_adapter(predicted_RM, composite_latents[0].shape[2:])
            gated_0 = self.hsfgm_0(composite_latents[0], rel_map_0)
            composite_latents[0] = self.zero_conv_0(gated_0)

            # Scale 1: 128 channels
            rel_map_1 = self.reliability_adapter(predicted_RM, composite_latents[1].shape[2:])
            gated_1 = self.hsfgm_1(composite_latents[1], rel_map_1)
            composite_latents[1] = self.zero_conv_1(gated_1)

            # Scale 2: 256 channels
            rel_map_2 = self.reliability_adapter(predicted_RM, composite_latents[2].shape[2:])
            gated_2 = self.hsfgm_2(composite_latents[2], rel_map_2)
            composite_latents[2] = self.zero_conv_2(gated_2)

            # Scale 3: 512 channels
            rel_map_3 = self.reliability_adapter(predicted_RM, composite_latents[3].shape[2:])
            gated_3 = self.hsfgm_3(composite_latents[3], rel_map_3)
            composite_latents[3] = self.zero_conv_3(gated_3)

        else:
            # Fallback: Standard ZeroConv (used during initial phases or if no RM is available)
            composite_latents[0] = self.zero_conv_0(composite_latents[0])
            composite_latents[1] = self.zero_conv_1(composite_latents[1])
            composite_latents[2] = self.zero_conv_2(composite_latents[2])
            composite_latents[3] = self.zero_conv_3(composite_latents[3])
        
        return composite_latents

    def pass_zero_conv(self, denoised_latent_list):
        """
        Applies HSFGM gating (if predicted_RM is provided) and ZeroConvs to the skip connections.
        Matches the logic in the forward() method.
        """
        gated_0, _, _, _, _ = self.cflm1(denoised_latent_list[0])
        denoised_latent_list[0] = self.zero_conv_0(gated_0)

        # Skip 1 (128ch)
        gated_1, _, _, _, _ = self.cflm1(denoised_latent_list[1])
        denoised_latent_list[1] = self.zero_conv_1(gated_1)

        # Skip 2 (256ch)
        gated_2, _, _, _, _ = self.cflm2(denoised_latent_list[2])
        denoised_latent_list[2] = self.zero_conv_2(gated_2)

        # Skip 3 (512ch)
        gated_3, _, _, _, _ = self.cflm3(denoised_latent_list[3])
        denoised_latent_list[3] = self.zero_conv_3(gated_3)
        return denoised_latent_list
        

    def decode(self, x, composite_latents=None, return_dict=True, 
               composite_latent_input=None, target_latent_input=None):
        """
        Decode method with support for CFLM color correction.
        
        Args:
            x: The latent to decode (usually the denoised latent).
            composite_latents: The skip connection features list.
            return_dict: Whether to return a DecoderOutput object.
            composite_latent_input: (Optional) The latent of the original composite image (required for CFLM).
            target_latent_input: (Optional) The ground truth latent (optional for CFLM training/guidance).
        """

        # 1. Post Quant Conv (Standard VAE step)
        if self.post_quant_conv is not None:
            x = self.post_quant_conv(x)

        # 2. Apply CFLM (Color Feature Linear Modulation)
        # Only applies if the reference composite latent is provided.
        if composite_latent_input is not None:
            # Apply feature extraction to the composite latent before CFLM
            # composite_latent_extracted = self.feature_extractor1(composite_latent_input)
            x = self.feature_extractor2(x)
            x, _, _ = self.cflm(x, None)
            x = self.feature_compressor1(x)

        # 3. Decode
        dec = self.Decoder(x, composite_latents=composite_latents, mid_control=self.mid_control)

        if not return_dict:
            return (dec, )
        else:
            return DecoderOutput(sample=dec)

    def forward(self, denoised_latents, denoised_img, composite_latent, target_img=None):
        """
        Modified forward pass to include Reliability and SAM masking.
        predicted_RM: (B, 4, 64, 64) - The latent reflection map from Phase 1.
        sam_masks: (B, 1, 512, 512) - High res SAM masks.
        """
        
        # 1. Prepare Main Decoder Input (Transmission)
        denoised_latents = denoised_latents / self.scale
        denoised_latents = self.post_quant_conv(denoised_latents) # (B, 4, 96, 96)
        # predicted_RM = predicted_RM / self.scale
        # predicted_RM = self.post_quant_conv(predicted_RM) # (B, 4, 96, 96)
        composite_latent = composite_latent / self.scale
        composite_latent = self.post_quant_conv(composite_latent) # (B, 4, 96, 96)
        # target_latent = target_latent / self.scale
        # target_latent = self.post_quant_conv(target_latent) # (B, 4, 96, 96)

        # 2. Get Encoder Features (denoised_latent_list)
        denoised_latent_list = self.Encoder(denoised_img, mid_control=self.mid_control)
        target_latent_list = [None] * len(denoised_latent_list)
        if target_img is not None and self.refiner_type == "hfam":
            target_latent_list = self.Encoder(target_img, mid_control=self.mid_control)
        # for i in range(len(denoised_latent_list)):
        #     print("denoised_latent_list[{}] shape: {}".format(i, denoised_latent_list[i].shape))
        
        gt_hists = []
        pred_hists = [] 
        gt_yh_gated_list = []
        pred_yh_gated_list = []
        # 3. Apply ReflectDiff-Zero Logic
        if self.skip_connection:
            
            # --- A. CFLM Color Anchoring (Bottleneck) ---  
            # Apply Color correction to the seed latent
            # composite_latent_extracted = self.feature_extractor1(composite_latent) #4->64
            # denoised_latents = self.feature_extractor2(denoised_latents)
            # target_latent_extracted = self.feature_extractor2(target_latent)
            # denoised_latents, pred_hist, gt_hist = self.cflm(denoised_latents, target_latent_extracted)
            # denoised_latents = self.feature_compressor1(denoised_latents)
            # print("hist min max:", pred_hist.min().item(), pred_hist.max().item())
            # print("gt hist min max:", gt_hist.min().item(), gt_hist.max().item())
            # --- B. HS-FGM Gating (Skip Connections) ---
            # predicted_RM = None
            # if predicted_RM is not None:
                # Loop through skips and apply HSFGM + ZeroConv
                
                # Skip 0 (128ch)
            gated_0, pred_hist0, gt_hist0, Yh_gated0, Yh_gt_gated0 = self.cflm1(denoised_latent_list[0], target_latent_list[0])
            denoised_latent_list[0] = self.zero_conv_0(gated_0)
            if pred_hist0 is not None:
                pred_hists.append(pred_hist0)
                gt_hists.append(gt_hist0)
            if Yh_gated0 is not None:
                pred_yh_gated_list.append(Yh_gated0)
                gt_yh_gated_list.append(Yh_gt_gated0)

            # Skip 1 (128ch)
            gated_1, pred_hist1, gt_hist1, Yh_gated1, Yh_gt_gated1 = self.cflm1(denoised_latent_list[1], target_latent_list[1])
            denoised_latent_list[1] = self.zero_conv_1(gated_1)
            if pred_hist1 is not None:
                pred_hists.append(pred_hist1)
                gt_hists.append(gt_hist1)
            if Yh_gated1 is not None:
                pred_yh_gated_list.append(Yh_gated1)
                gt_yh_gated_list.append(Yh_gt_gated1)

            # Skip 2 (256ch)
            gated_2, pred_hist2, gt_hist2, Yh_gated2, Yh_gt_gated2 = self.cflm2(denoised_latent_list[2], target_latent_list[2])
            denoised_latent_list[2] = self.zero_conv_2(gated_2)
            if pred_hist2 is not None:
                pred_hists.append(pred_hist2)
                gt_hists.append(gt_hist2)
            if Yh_gated2 is not None:
                pred_yh_gated_list.append(Yh_gated2)
                gt_yh_gated_list.append(Yh_gt_gated2)

            # Skip 3 (512ch)
            gated_3, pred_hist3, gt_hist3, Yh_gated3, Yh_gt_gated3 = self.cflm3(denoised_latent_list[3], target_latent_list[3])
            denoised_latent_list[3] = self.zero_conv_3(gated_3)
            if pred_hist3 is not None:
                pred_hists.append(pred_hist3)
                gt_hists.append(gt_hist3)
            if Yh_gated3 is not None:
                pred_yh_gated_list.append(Yh_gated3)
                gt_yh_gated_list.append(Yh_gt_gated3)

            # else:
            #     # Fallback to standard ZeroConv if no reliability map provided (e.g. initial testing)
            #     composite_latent_list[0] = self.zero_conv_0(composite_latent_list[0])
            #     composite_latent_list[1] = self.zero_conv_1(composite_latent_list[1])
            #     composite_latent_list[2] = self.zero_conv_2(composite_latent_list[2])
            #     composite_latent_list[3] = self.zero_conv_3(composite_latent_list[3])
            
            if self.mid_control:
                denoised_latent_list[4] = self.quant_conv(denoised_latent_list[4])
                denoised_latent_list[4] = self.zero_conv_4(denoised_latent_list[4])

        # 4. Decode
        restored_img = self.Decoder(denoised_latents, 
                                    composite_latents=denoised_latent_list, 
                                    mid_control=self.mid_control)

        # if self.residual:
        #     return composite_img - restored_img, gt_hist, pred_hist

        return restored_img, gt_hists, pred_hists, gt_yh_gated_list, pred_yh_gated_list

class color_extra(nn.Module):
    def __init__(self, channels):
        super(color_extra, self).__init__()

        self.block1 = nn.Sequential(nn.Conv2d(channels, 256, kernel_size=1, stride=1),
                                    nn.AdaptiveAvgPool2d((channels, 1)),
                                    nn.Softmax(dim=2))

        self.linear = nn.Linear(256, channels)

        self.conv_out = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

        self.relu = nn.LeakyReLU()

    def forward(self, raw, gt=None):

        b, c, h, w = raw.shape
        # print(raw.shape)

        hist = self.relu(self.linear(self.block1(raw).permute(0, 3, 2, 1).squeeze(1)))
        if gt is not None:
            gt_hist = self.relu(self.linear(self.block1(gt).permute(0, 3, 2, 1).squeeze(1)))
        else:
            gt_hist =None

        raw_reshape = rearrange(raw, 'b c h w -> b c (h w)')

        color_fea = hist @ raw_reshape
        color_fea = rearrange(color_fea, 'b c (h w) -> b c h w', h=h, w=w)

        color_fea_out = self.relu(self.conv_out(color_fea))

        return color_fea_out, hist, gt_hist


class Color_Attention(nn.Module):
    def __init__(self, dim=64, num_heads=4, bias=False):
        super(Color_Attention, self).__init__()
        self.num_heads = num_heads
        self.q_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.k_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.v_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=(1, 1), padding=0, bias=bias)

    def forward(self, input, color):
        b, c, h, w = input.shape

        q, k, v = self.q_layer(color), self.k_layer(input), self.v_layer(input)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class Color_Attention_v2(nn.Module):
    def __init__(self, dim=64, num_heads=4, bias=False):
        super(Color_Attention_v2, self).__init__()
        self.num_heads = num_heads
        self.q_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.k_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.v_layer = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=(1, 1), padding=0, bias=bias)

        self.dwt = DWTForward(J=1, mode='zero', wave='haar')
        self.idwt = DWTInverse(mode='zero', wave='haar')

    def forward(self, input, color, gt=None):
        b, c, h, w = input.shape
        Yl, Yh = self.dwt(input)
        # print("Input shape:", input.shape)
        # print("Yl shape:", Yl.shape)
        # print("len Yh:", len(Yh))
        # print("Yh[0] shape:", Yh[0].shape)
        Yh_gated = [self.v_layer(Yh[0][:,:,i,:,:]).squeeze(2) for i in range(Yh[0].shape[2])]
        Yh_gated = torch.stack(Yh_gated, dim=2)

        if gt is not None:
            _, Yh_gt = self.dwt(gt)
            Yh_gt_gated = [self.v_layer(Yh_gt[0][:,:,i,:,:]).squeeze(2) for i in range(Yh_gt[0].shape[2])]
            Yh_gt_gated = torch.stack(Yh_gt_gated, dim=2)
        else:
            Yh_gt_gated = None
        # print("Yh_gated shape:", Yh_gated.shape)
        v = self.idwt((Yl, [Yh_gated]))
        v = v[:, :, :h, :w]  # Crop to original size (DWT may pad odd dimensions)

        q, k, v = self.q_layer(color), self.k_layer(input), v

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out, Yh_gated, Yh_gt_gated


class HCCM(nn.Module):
    def __init__(self, channels):
        super(HCCM, self).__init__()

        self.blocks0 = Res_block(channels, channels)

        self.color_extra = color_extra(channels)

        # self.color_attention = Color_Attention(channels, num_heads=4, bias=False)
        self.color_attention = Color_Attention_v2(channels, num_heads=4, bias=False)

        self.blocks1 = Res_block(channels, channels)

        self.softmax = nn.Softmax(dim=2)

    def forward(self, gray, gt=None):
        out = self.blocks0(gray)
        color_fea, pred_hist, gt_hist = self.color_extra(gray, gt)
        out_colored, Yh_gated, Yh_gt_gated = self.color_attention(out, color_fea, gt)
        out_colored = self.blocks1(out_colored)

        return out_colored, pred_hist, gt_hist, Yh_gated, Yh_gt_gated

class Res_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Res_block, self).__init__()

        sequence = []

        sequence += [
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=1)
        ]

        self.model = nn.Sequential(*sequence)

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=0)

    def forward(self, x):
        out = self.model(x) + self.conv(x)

        return out
