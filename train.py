import os
import pickle
import torch

# -------------------------- 1. Global GPU Environment Configuration --------------------------
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
#os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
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

# -------------------------- 2. Import Core Modules (Only Training Related) --------------------------
from detectron2.utils.logger import setup_logger
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog

# Critical: Import three versions of chlMamba FPN Backbone (ensure correct path)
from detectron2.modeling.backbone.chlMamba import (
    build_chlmamba_t_backbone,
    build_chlmamba_s_backbone,
    build_chlmamba_b_backbone
)

# -------------------------- 3. Version Switch Configuration (Only Training Related) --------------------------
VERSION = "t"  # Options: "t" (Tiny), "s" (Small), "b" (Base)
assert VERSION in ["t", "s", "b"], "VERSION must be one of 't'/'s'/'b'"

# Auto-configure based on version: only training related config
version_config = {
    "t": {
        "backbone_name": "build_chlmamba_t_backbone",
        "model_name": "ChlMamba-t",
        "output_dir": "./output/chloroplast_seg_chlmamba_t",
        "cfg_save_path": "OD_cfg_chlmamba_t_fpn.pickle",
        "base_lr": 0.002,  # Adapted for 48M parameters
        "drop_path_rate": 0.15
    },
    "s": {
        "backbone_name": "build_chlmamba_s_backbone",
        "model_name": "ChlMamba-s",
        "output_dir": "./output/chloroplast_seg_chlmamba_s",
        "cfg_save_path": "OD_cfg_chlmamba_s_fpn.pickle",
        "base_lr": 0.003,  # Adapted for 70M parameters
        "drop_path_rate": 0.2
    },
    "b": {
        "backbone_name": "build_chlmamba_b_backbone",
        "model_name": "ChlMamba-b",
        "output_dir": "./output/chloroplast_seg_chlmamba_b",
        "cfg_save_path": "OD_cfg_chlmamba_b_fpn.pickle",
        "base_lr": 0.004,  # Adapted for 108M parameters
        "drop_path_rate": 0.25
    }
}[VERSION]

# Extract version configurations (only training related)
backbone_name = version_config["backbone_name"]
model_name = version_config["model_name"]
output_dir = version_config["output_dir"]
cfg_save_path = version_config["cfg_save_path"]
base_lr = version_config["base_lr"]
drop_path_rate = version_config["drop_path_rate"]

# -------------------------- 4. Basic Static Configuration (Training Only) --------------------------
# Category and dataset configuration (1 class: chloroplast)
num_classes = 1
class_names = ["chloroplast"]

# Dataset paths (keep original user paths)
train_dataset_name = "LP_train"
train_images_path = "./dataset/chloroplast/rice/train/images"
train_json_annot_path = "./dataset/chloroplast/rice/train.json"

# Test dataset config is kept only for dataset registration (no evaluation)
test_dataset_name = "LP_test"
test_images_path = "./dataset/chloroplast/rice/test/images"
test_json_annot_path = "./dataset/chloroplast/rice/test.json"

# Optional: chlMamba pretrained weights path (fill if available; comment out otherwise)
PRETRAINED_WEIGHTS_PATH = ""  # Example: "./chlmamba_small_1k.pth"
USE_PRETRAINED = len(PRETRAINED_WEIGHTS_PATH) > 0 and os.path.exists(PRETRAINED_WEIGHTS_PATH)

# -------------------------- 5. Dataset Registration (Only Registration, No Evaluation) --------------------------
def register_datasets():
    # Register training set (check if already registered to avoid duplicate errors)
    if train_dataset_name not in DatasetCatalog.list():
        register_coco_instances(
            name=train_dataset_name,
            metadata={},
            json_file=train_json_annot_path,
            image_root=train_images_path
        )
    # Register test set (only for dataset completeness, no evaluation)
    if test_dataset_name not in DatasetCatalog.list():
        register_coco_instances(
            name=test_dataset_name,
            metadata={},
            json_file=test_json_annot_path,
            image_root=test_images_path
        )

    # Set Metadata
    MetadataCatalog.get(train_dataset_name).set(
        thing_classes=class_names,
        json_file=train_json_annot_path,
        image_root=train_images_path
    )
    MetadataCatalog.get(test_dataset_name).set(
        thing_classes=class_names,
        json_file=test_json_annot_path,
        image_root=test_images_path
    )
    print("✅ Dataset registration completed!")

# -------------------------- 6. Core Configuration: chlMamba + Mask R-CNN (Training Only) --------------------------
def get_train_cfg(
        train_dataset_name,
        test_dataset_name,
        num_classes,
        output_dir
):
    cfg = get_cfg()  # Initialize empty configuration

    # -------------------------- 1. Meta-Architecture & Backbone Configuration --------------------------
    cfg.MODEL.META_ARCHITECTURE = "GeneralizedRCNN"
    cfg.MODEL.MASK_ON = True  # Enable segmentation branch
    cfg.MODEL.BACKBONE.NAME = backbone_name  # Load chlMamba FPN Backbone

    # Critical modification: FPN input feature names match chlMamba output (m2/m3/m4/m5)
    cfg.MODEL.FPN.IN_FEATURES = ["m2", "m3", "m4", "m5"]
    cfg.MODEL.FPN.OUT_CHANNELS = 256  # FPN unified output channels
    cfg.MODEL.FPN.USE_CPU_ROI_BOX_HEAD = False

    # Optional: Load chlMamba pretrained weights
    if USE_PRETRAINED:
        cfg.MODEL.CHLMAMBA_PRETRAINED = True
        cfg.MODEL.CHLMAMBA_PRETRAINED_PATH = PRETRAINED_WEIGHTS_PATH
        cfg.MODEL.CHLMAMBA_PRETRAINED_STRICT = False

    # -------------------------- 2. Anchor & RPN Configuration (Small Object Adaptation) --------------------------
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[8], [16], [32], [64], [128]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]
    cfg.MODEL.ANCHOR_GENERATOR.OFFSET = 0.0

    cfg.MODEL.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    cfg.MODEL.RPN.PRE_NMS_TOPK_TRAIN = 2000
    cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = 1000
    cfg.MODEL.RPN.POST_NMS_TOPK_TRAIN = 1000
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 1000
    cfg.MODEL.RPN.NMS_THRESH = 0.7

    # -------------------------- 3. ROI Heads Configuration --------------------------
    cfg.MODEL.ROI_HEADS.NAME = "StandardROIHeads"
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.25

    # Box Head
    cfg.MODEL.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = 3
    cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION = 7
    cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO = 0
    cfg.MODEL.ROI_BOX_HEAD.CONV_DIM = 256
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = 1024

    # Mask Head
    cfg.MODEL.ROI_MASK_HEAD.NAME = "MaskRCNNConvUpsampleHead"
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 14
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 256
    cfg.MODEL.ROI_MASK_HEAD.UPSAMPLE_SCALE = 2

    # -------------------------- 4. Dataset & DataLoader Configuration --------------------------
    cfg.DATASETS.TRAIN = (train_dataset_name,)
    cfg.DATASETS.TEST = (test_dataset_name,)  # Empty test set (no evaluation)
    cfg.DATALOADER.NUM_WORKERS = 8
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = True
    cfg.DATALOADER.SAMPLER_TRAIN = "TrainingSampler"

    # -------------------------- 5. Input Image Configuration --------------------------
    # minimum image size for the train set
    cfg.INPUT.MIN_SIZE_TRAIN = (400,540)
    # maximum image size for the train set
    cfg.INPUT.MAX_SIZE_TRAIN = 2333
    # minimum image size for the test set
    cfg.INPUT.MIN_SIZE_TEST = 400
    # maximum image size for the test set
    cfg.INPUT.MAX_SIZE_TEST = 1333

    # -------------------------- 6. Optimizer Configuration --------------------------
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = base_lr
    cfg.SOLVER.MAX_ITER = 150000
    cfg.SOLVER.STEPS = (110000, 140000)
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.CHECKPOINT_PERIOD = 5000
    cfg.SOLVER.WEIGHT_DECAY = 0.0001
    cfg.SOLVER.WARMUP_ITERS = 2000
    cfg.SOLVER.WARMUP_FACTOR = 1e-3

    cfg.TEST.EVAL_PERIOD = 5000
    # -------------------------- 7. Device & Output Configuration --------------------------
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.OUTPUT_DIR = output_dir

    return cfg

# # -------------------------- 7. Custom Trainer (Pure Training, No Evaluation) --------------------------
# class CustomTrainer(DefaultTrainer):
#     # Remove evaluator (no evaluation needed)
#     pass
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
class CustomTrainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "evaluation")
        os.makedirs(output_folder, exist_ok=True)
        return COCOEvaluator(
            dataset_name=dataset_name,
            tasks=["bbox", "segm"],  # 同时评估检测和分割
            distributed=torch.distributed.is_initialized() if torch.distributed.is_available() else False,
            output_dir=output_folder,
            allow_cached_coco=True
        )
# -------------------------- 8. Main Process: Only Training --------------------------
if __name__ == '__main__':
    setup_logger()

    # 1. Register datasets
    register_datasets()

    # 2. Get training configuration
    cfg = get_train_cfg(
        train_dataset_name=train_dataset_name,
        test_dataset_name=test_dataset_name,
        num_classes=num_classes,
        output_dir=output_dir
    )

    # 3. Save configuration (optional, can comment out if not needed)
    with open(cfg_save_path, 'wb') as f:
        pickle.dump(cfg, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ Configuration saved to: {cfg_save_path}")

    # 4. Create output directory
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    print(f"✅ Training outputs will be saved to: {cfg.OUTPUT_DIR}")

    # 5. Start training
    trainer = CustomTrainer(cfg)
    trainer.resume_or_load(resume=True)  # True: resume from checkpoint; False: start from scratch
    print(f"🚀 Starting {model_name}+Mask R-CNN training...")
    print(f"📌 Training Configuration: VERSION={VERSION}")
    trainer.train()
    print("🎉 Training completed! (No evaluation performed)")