import os
import cv2
import torch

# -------------------------- 1. Global GPU Environment Configuration --------------------------
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Single-GPU training (use GPU index 0)

# Check GPU availability
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    # GPU computation test
    x = torch.tensor([1, 2, 3], device=device)
    y = torch.tensor([4, 5, 6], device=device)
    print(f"GPU computation test result: {x + y}")
else:
    device = torch.device("cpu")
    print("No GPU detected, using CPU (training is extremely slow, not recommended)")
import argparse
import matplotlib.pyplot as plt
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import pickle
from detectron2.modeling.backbone.focusMamba import (
    build_focusmamba_t_backbone,  # Tiny (≈48M parameters)
    build_focusmamba_s_backbone,  # Small (≈70M parameters)
    build_focusmamba_b_backbone   # Base (≈108M parameters)
)

# -------------------------- Configuration --------------------------
def get_predictor(model_version, model_path, cfg_path):
    """Load trained model and create predictor"""
    # Load saved config
    with open(cfg_path, 'rb') as f:
        cfg = pickle.load(f)

    # Update inference config
    cfg.MODEL.WEIGHTS = model_path
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Confidence threshold for prediction
    cfg.DATASETS.TEST = ("LP_test",)

    # Create predictor
    predictor = DefaultPredictor(cfg)
    # Get metadata (for visualization)
    metadata = MetadataCatalog.get("LP_train")
    metadata.thing_classes = ["chloroplast"]

    return predictor, metadata


def predict_single_image(predictor, metadata, img_path, save_dir):
    """Predict single image and save results"""
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Cannot read image {img_path}")
        return

    # Predict
    outputs = predictor(img)

    # Visualize prediction
    v = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1.0)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    vis_img = out.get_image()[:, :, ::-1]

    # Save visualization and mask
    img_name = os.path.basename(img_path)
    vis_save_path = os.path.join(save_dir, f"vis_{img_name}")
    cv2.imwrite(vis_save_path, vis_img)

    # Save mask (binary mask for chloroplast)
    instances = outputs["instances"]
    if len(instances) > 0:
        masks = instances.pred_masks.cpu().numpy()
        # Combine all masks
        combined_mask = masks.sum(axis=0).astype('uint8') * 255
        mask_save_path = os.path.join(save_dir, f"mask_{img_name}")
        cv2.imwrite(mask_save_path, combined_mask)

    print(f"Successfully processed: {img_name}")
    print(f"Visualization saved to: {vis_save_path}")
    if len(instances) > 0:
        print(f"Mask saved to: {mask_save_path}")


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Chloroplast Segmentation Inference")
    parser.add_argument("--version", type=str, required=True, choices=["t", "s", "b"],
                        help="Model version: t (Tiny), s (Small), b (Base)")
    parser.add_argument("--img_path", type=str, required=True,
                        help="Path to input image (single file or directory)")
    parser.add_argument("--model_path", type=str, default="",
                        help="Path to trained model (e.g., ./output/.../model_final.pth). If empty, auto-detect based on version")
    parser.add_argument("--cfg_path", type=str, default="",
                        help="Path to config file (e.g., OD_cfg_focusmamba_b_fpn.pickle). If empty, auto-detect based on version")

    args = parser.parse_args()

    # Auto-detect model/config path if not provided
    version_config = {
        "t": {
            "model_dir": "./output/chloroplast_seg_focusmamba_t",
            "cfg_path": "OD_cfg_focusmamba_t_fpn.pickle"
        },
        "s": {
            "model_dir": "./output/chloroplast_seg_focusmamba_s",
            "cfg_path": "OD_cfg_focusmamba_s_fpn.pickle"
        },
        "b": {
            "model_dir": "./output/chloroplast_seg_focusmamba_b",
            "cfg_path": "OD_cfg_focusmamba_b_fpn.pickle"
        }
    }[args.version]

    model_path = args.model_path if args.model_path else os.path.join(version_config["model_dir"], "model_final.pth")
    cfg_path = args.cfg_path if args.cfg_path else version_config["cfg_path"]

    # Check file existence
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    # Create save directory
    save_dir = f"./inference_results_{args.version}"
    os.makedirs(save_dir, exist_ok=True)

    # Load predictor
    print(f"Loading model from: {model_path}")
    predictor, metadata = get_predictor(args.version, model_path, cfg_path)

    # Process image(s)
    if os.path.isfile(args.img_path):
        # Single image
        predict_single_image(predictor, metadata, args.img_path, save_dir)
    elif os.path.isdir(args.img_path):
        # Directory of images
        img_files = [f for f in os.listdir(args.img_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        for img_file in img_files:
            img_path = os.path.join(args.img_path, img_file)
            predict_single_image(predictor, metadata, img_path, save_dir)
    else:
        raise ValueError(f"Invalid image path: {args.img_path} (must be file or directory)")

    print(f"\nAll results saved to: {save_dir}")


if __name__ == "__main__":
    main()