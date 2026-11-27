import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import tifffile

# --- Model Definitions (from evaluate_2.8.py) ---
class SiameseEncoder(nn.Module):
    def __init__(self, out_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2,  16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(inplace=False),
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=False),
            nn.Conv2d(32, out_channels, 1),
        )
    def forward(self, tiff_norm, mask):
        x = torch.stack([tiff_norm, mask], dim=1)
        out = self.net(x)
        return out * mask.unsqueeze(1)

def project_and_sample(pts_3d, feat_maps, view_angles_rad):
    B, N, _ = pts_3d.shape
    V, C    = feat_maps.shape[1], feat_maps.shape[2]
    per_view_feats = []
    for v in range(V):
        theta = view_angles_rad[v]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        x  = pts_3d[..., 0]; y  = pts_3d[..., 1]; z  = pts_3d[..., 2]
        xr =  cos_t * x + sin_t * z
        yr =  y
        grid = torch.stack([xr, yr], dim=-1).unsqueeze(1)
        fmap = feat_maps[:, v]
        sampled = F.grid_sample(fmap, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        sampled = sampled.squeeze(2).permute(0, 2, 1)
        per_view_feats.append(sampled)
    stacked = torch.stack(per_view_feats, dim=2)
    return torch.cat([stacked.mean(dim=2), stacked.var(dim=2)], dim=-1)

def positional_encoding(x, L, alpha=None):
    freqs = 2.0 ** torch.arange(L, dtype=torch.float32, device=x.device)
    x_freq = x.unsqueeze(-1) * freqs * math.pi
    sin_part = torch.sin(x_freq)
    cos_part = torch.cos(x_freq)
    if alpha is not None:
        k = torch.arange(L, dtype=torch.float32, device=x.device)
        w = torch.clamp(alpha - k, 0.0, 1.0)
        w = 0.5 * (1 - torch.cos(math.pi * w)).view(1, 1, 1, L)
        sin_part = sin_part * w; cos_part = cos_part * w
    return torch.cat([sin_part, cos_part], dim=-1).flatten(-2)

class ThermamNeRFMLP(nn.Module):
    def __init__(self, pos_enc_dim, feat_dim, hidden=256, n_layers=4):
        super().__init__()
        in_dim = pos_enc_dim + feat_dim
        layers  = [nn.Linear(in_dim, hidden), nn.ReLU(inplace=False)]
        self.layers  = nn.ModuleList()
        self.skip_at = n_layers // 2 - 1
        prev = in_dim
        for i in range(n_layers - 1):
            if i == self.skip_at:
                self.layers.append(nn.Linear(prev + in_dim, hidden))
            else:
                self.layers.append(nn.Linear(prev, hidden))
            prev = hidden
        self.sigma_head = nn.Linear(hidden, 1)
        self.temp_head  = nn.Linear(hidden, 1)
    def forward(self, pe, feat):
        x0 = torch.cat([pe, feat], dim=-1)
        h = x0
        for i, layer in enumerate(self.layers):
            if i == self.skip_at: h = torch.cat([h, x0], dim=-1)
            h = F.relu(layer(h), inplace=False)
        return F.softplus(self.sigma_head(h)), torch.sigmoid(self.temp_head(h))

def get_rays(H, W, angle_deg, device):
    theta = math.radians(angle_deg)
    cam_dir = torch.tensor([-math.sin(theta), 0.0, math.cos(theta)], device=device)
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    right = torch.tensor([math.cos(theta), 0.0, math.sin(theta)], device=device)
    up    = torch.tensor([0.0, 1.0, 0.0], device=device)
    origins = (grid_x.flatten().unsqueeze(1) * right.unsqueeze(0) + grid_y.flatten().unsqueeze(1) * up.unsqueeze(0))
    dirs = cam_dir.unsqueeze(0).expand(H * W, -1)
    return origins, dirs

def volume_render(sigma, T_field, deltas, density_scale):
    sigma = sigma * density_scale
    alpha = 1.0 - torch.exp(-sigma * deltas.unsqueeze(0))
    T_trans = torch.cumprod(torch.cat([torch.ones(alpha.shape[0], 1, device=alpha.device), 1.0 - alpha[:, :-1] + 1e-10], dim=1), dim=1)
    weights = alpha * T_trans
    rendered_mask = weights.sum(dim=1)
    return rendered_mask

@torch.no_grad()
def render_view(encoder, mlp, tiffs_norm, masks, view_idx, cfg, device):
    H = W = cfg['img_size']
    angle = cfg['view_angles_deg'][view_idx]
    view_angles_rad = torch.tensor([math.radians(a) for a in cfg['view_angles_deg']], device=device)
    feat_maps = torch.stack([encoder(tiffs_norm[v:v+1], masks[v:v+1]) for v in range(cfg['n_views'])], dim=1)
    rays_o, rays_d = get_rays(H, W, angle, device)
    near, far, n_samples = cfg['near'], cfg['far'], cfg['n_samples']
    t_vals = torch.linspace(near, far, n_samples, device=device)
    deltas = torch.cat([t_vals[1:] - t_vals[:-1], torch.tensor([1e-3], device=device)])
    all_mask = []
    chunk = 2048
    alpha = float(cfg['pos_enc_L'])
    for i in range(0, rays_o.shape[0], chunk):
        ro = rays_o[i:i+chunk]
        rd = rays_d[i:i+chunk]
        pts = (ro.unsqueeze(1) + t_vals.view(1, -1, 1) * rd.unsqueeze(1)).unsqueeze(0)
        pts_flat = pts.reshape(1, -1, 3)
        pe = positional_encoding(pts_flat, L=cfg['pos_enc_L'], alpha=alpha)
        feat = project_and_sample(pts_flat, feat_maps, view_angles_rad)
        sigma, T_pred = mlp(pe, feat)
        
        if angle <= -80: sigma = sigma.masked_fill(pts_flat[..., 0:1] > 0.1, 0.0)
        elif angle >= 80: sigma = sigma.masked_fill(pts_flat[..., 0:1] < -0.1, 0.0)
            
        sigma = sigma.squeeze(-1).squeeze(0).reshape(pts.shape[1], n_samples)
        all_mask.append(volume_render(sigma, None, deltas, cfg['density_scale']))
    return torch.cat(all_mask).reshape(H, W)

# --- Visualization Logic ---
def calculate_metrics(A, B):
    TP = A & B
    FP = A & ~B
    FN = ~A & B
    TN = ~A & ~B
    tp_c, fp_c, fn_c = np.sum(TP), np.sum(FP), np.sum(FN)
    dice = 2 * tp_c / (2 * tp_c + fp_c + fn_c) if (2*tp_c + fp_c + fn_c) > 0 else 1.0
    jaccard = tp_c / (tp_c + fp_c + fn_c) if (tp_c + fp_c + fn_c) > 0 else 1.0
    return TP, FP, FN, TN, dice, jaccard

def plot_evaluation(ax, A, B, title_prefix, A_name, B_name, show_legend=False):
    TP, FP, FN, TN, dice, jaccard = calculate_metrics(A, B)
    img = np.ones((A.shape[0], A.shape[1], 3))
    img[TN] = [0.05, 0.05, 0.05] # Dark background for medical images
    img[TP] = [0.2, 0.8, 0.2] # Green
    img[FP] = [0.9, 0.2, 0.2] # Red
    img[FN] = [0.2, 0.2, 0.9] # Blue
    ax.imshow(img)
    ax.set_title(f"{title_prefix}\nDice: {dice:.3f} | IoU: {jaccard:.3f}", fontsize=11)
    ax.axis('off')
    if show_legend:
        legend_elements = [
            mpatches.Patch(color=[0.2, 0.8, 0.2], label=f'TP ({A_name} & {B_name})'),
            mpatches.Patch(color=[0.9, 0.2, 0.2], label=f'FP (Only {A_name})'),
            mpatches.Patch(color=[0.2, 0.2, 0.9], label=f'FN (Only {B_name})'),
        ]
        ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=9)

def load_img(path, size=128):
    return np.array(Image.open(path).convert('L').resize((size, size), Image.NEAREST)) > 127

def load_tiff(path, size=128):
    arr = tifffile.imread(path).astype(np.float32)
    if arr.ndim == 3: arr = arr[..., 0]
    img = np.array(Image.fromarray(arr, mode='F').resize((size, size), Image.BILINEAR))
    tmin, tmax = img.min(), img.max()
    return (img - tmin) / (tmax - tmin + 1e-6)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    cfg = {
        'img_size': 128, 'n_views': 5, 'view_angles_deg': [-90, -45, 0, 45, 90],
        'feat_channels': 32, 'pos_enc_L': 8, 'mlp_hidden': 256, 'mlp_layers': 4,
        'n_samples': 256, 'near': -1.0, 'far': 1.0, 'density_scale': 10.0
    }
    
    # 1. Load actual data for Patient_1 (Benign)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import config  # all paths live in <repo>/config.py
    gt_dir = str(config.GT_MASK_DIR / "Patient_13" / "benign")
    unet_dir = str(config.UNET_MASK_DIR / "Patient_13" / "benign")
    tiff_dir = str(config.TIFF_DIR / "Patient_13" / "benign")
    
    view_files = [
        ("Right Lateral", "Right Lateral (90Â°).png", "Right Lateral (90°)_unet_mask.png", "Right Lateral (90°).tiff"),
        ("Right Oblique", "Right Oblique (45Â°).png", "Right Oblique (45°)_unet_mask.png", "Right Oblique (45°).tiff"),
        ("Anterior (Frontal)", "Anterior (Front).png", "Anterior (Front)_unet_mask.png", "Anterior (Front).tiff"),
        ("Left Oblique", "Left Oblique (45Â°).png", "Left Oblique (45°)_unet_mask.png", "Left Oblique (45°).tiff"),
        ("Left Lateral", "Left Lateral (90Â°).png", "Left Lateral (90°)_unet_mask.png", "Left Lateral (90°).tiff")
    ]
    
    # Load all 5 views for NeRF
    tiffs_norm, masks_unet = [], []
    for name, gt_f, unet_f, tiff_f in view_files:
        try:
            tiffs_norm.append(load_tiff(os.path.join(tiff_dir, tiff_f)))
            masks_unet.append(load_img(os.path.join(unet_dir, unet_f)))
        except FileNotFoundError:
            tiffs_norm.append(load_tiff(os.path.join(tiff_dir, tiff_f.replace("°", "Â°"))))
            masks_unet.append(load_img(os.path.join(unet_dir, unet_f.replace("°", "Â°"))))
            
    tiffs_norm = torch.tensor(np.stack(tiffs_norm), dtype=torch.float32).to(device)
    masks_unet_t = torch.tensor(np.stack(masks_unet), dtype=torch.float32).to(device)
    
    # 2. Setup TherMAM-NeRF 3D
    print("Loading TherMAM-NeRF weights...")
    encoder = SiameseEncoder(out_channels=32).to(device)
    mlp = ThermamNeRFMLP(pos_enc_dim=48, feat_dim=64).to(device)
    
    # Thesis figure used the v2.8 checkpoint (kept in the `thesis-final` tag); v3.0 is the shipped model.
    ckpt_path = str(config.NERF_CKPT_TRAINED)
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(ckpt['encoder'])
    mlp.load_state_dict(ckpt['mlp'])
    encoder.eval(); mlp.eval()
    
    # 3. Target views: Frontal (2), Oblique (1), Lateral (0)
    target_views = [2, 1, 0]
    patient_id = os.path.basename(os.path.dirname(gt_dir))
    
    for v_idx in target_views:
        v_name, gt_f, unet_f, _ = view_files[v_idx]
        
        # Load GT for this view
        try:
            M_gt = load_img(os.path.join(gt_dir, gt_f))
        except FileNotFoundError:
            M_gt = load_img(os.path.join(gt_dir, gt_f.replace("°", "Â°")))
            
        M_pred_unet = masks_unet[v_idx]
        
        print(f"Rendering 3D model reprojection for {v_name}...")
        M_pred_nerf_t = render_view(encoder, mlp, tiffs_norm, masks_unet_t, view_idx=v_idx, cfg=cfg, device=device)
        M_pred_nerf = (M_pred_nerf_t.cpu().numpy() > 0.5)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        
        plot_evaluation(
            axes[0], A=M_pred_unet, B=M_gt, 
            title_prefix=f"Tahap 1: U-Net",
            A_name="U-Net", B_name="GT", show_legend=True
        )
        
        plot_evaluation(
            axes[1], A=M_pred_nerf, B=M_pred_unet, 
            title_prefix=f"Tahap 2: NeRF 3D",
            A_name="NeRF", B_name="U-Net", show_legend=True
        )
        
        plt.suptitle(f"Visualisasi Evaluasi Metrik Dice & Jaccard ({patient_id} - {v_name})\nMenggunakan Data Aktual & Model 3D", fontsize=16, y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.25)
        
        safe_vname = v_name.split('(')[0].strip().replace(' ', '_')
        out_file = f'dice_evaluation_{patient_id}_{safe_vname}.png'
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {out_file}")
        plt.close(fig)

if __name__ == "__main__":
    main()
