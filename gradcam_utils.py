"""Grad-CAM: modelin kararinda goruntunun hangi bolgesinin etkili oldugunu gosteren isi haritasi."""
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from models import gradcam_target_layer


def predict_with_gradcam(model, arch: str, x: torch.Tensor, rgb_img: np.ndarray, device: str = "cpu"):
    """x: (1,3,H,W) on-islenmis goruntu, rgb_img: 0-1 araliginda (H,W,3) gorsel.
    Dondurur: probs (K,), pred_idx, heatmap (H,W), overlay (H,W,3 uint8)."""
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())
    with GradCAM(model=model, target_layers=[gradcam_target_layer(model, arch)]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    overlay = show_cam_on_image(rgb_img, heat, use_rgb=True)
    return probs, pred, heat, overlay
