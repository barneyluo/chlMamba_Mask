# chlMamba+Mask R-CNN for Rice Flag Leaf Chloroplast Segmentation
This guide provides step-by-step instructions for training a chloroplast segmentation model and running inference on rice flag leaf images using `train.py` (pure training) and `evaluate.py` (independent inference script).

## 1. File Overview
| File Name | Core Function | Key Notes |
|-----------|---------------|-----------|
| `train.py` | Pure training script for chlMamba backbone + Mask R-CNN | Outputs model checkpoints (no evaluation metrics) |
| `evaluate.py` | Independent inference script | Loads trained models to predict/visualize chloroplast segmentation on input images |
| Dependent File | `detectron2/modeling/backbone/chlMamba.py` | Implementation of chlMamba backbone (must be placed in the specified Detectron2 path) |

## 2. Dataset Preparation
### 2.1 Dataset Format
If the `dataset` folder is **at the same level as `train.py`** (recommended structure), use the following directory layout:
```
# Recommended structure (dataset & train.py are siblings)
your_project/
├── train.py           # Training script
├── evaluate.py        # Inference script
└── dataset/           # Dataset folder (same level as train.py)
    └── chloroplast/
        ├── rice/
        │   ├── train/
        │   │   └── image/  # Training images (.jpg/.png)
        │   └── test/
        │       └── image/  # Test images (registered only, no evaluation in training)
        ├── rice_train.json  # Training annotations (COCO format)
        └── rice_test.json   # Test annotations (registered only)
```

### 2.1.1 Dataset Download
You can obtain the rice flag leaf chloroplast dataset from Kaggle: [Rice Flag Leaf Chloroplast WGP Dataset](https://www.kaggle.com/datasets/barneyluo/rice-flag-leaf-chloroplast-wgp-dataset). The dataset includes raw images and a `to_coco.py` script to convert annotations to the required COCO format (critical for model training).

### 2.2 Valid Path Writing for Sibling Dataset Folder
Yes, you can use `./dataset/chloroplast/rice/train/image` (the `./` denotes the **current working directory**—i.e., the folder containing `train.py`). This is the correct relative path when `dataset` and `train.py` are at the same level.

### 2.3 Annotation Requirements
- Annotation Type: Instance segmentation (single class: `chloroplast`)
- Export Format: COCO-style JSON file (use the provided `to_coco.py` from the Kaggle dataset to convert annotations, or use tools like LabelMe, VGG Image Annotator)

## 3. Model Training with `train.py`
### 3.1 Configure Training Parameters
Open `train.py` and modify the following key settings (update paths to match the sibling `dataset` folder):

#### 3.1.1 Model Version Switch (Core)
Choose from three chlMamba versions (adjust based on GPU memory):
```python
VERSION = "b"  # Options: 
               # "t" (Tiny, ≈51.35M parameters)
               # "s" (Small, ≈67.6M parameters)
               # "b" (Base, ≈109.14M parameters)
```
- ≤16GB GPU memory: Use `VERSION="t"` or `VERSION="s"`
- ≥24GB GPU memory: Use `VERSION="b"` (highest accuracy)

#### 3.1.2 Dataset Paths (Mandatory for Sibling `dataset` Folder)
Update paths to use the sibling `dataset` folder (replace the original paths with these):
```python
# Training set paths (dataset & train.py are siblings)
train_images_path = "./dataset/chloroplast/rice/train/image"
train_json_annot_path = "./dataset/chloroplast/rice_train.json"

# Test set paths (registered only, no evaluation)
test_images_path = "./dataset/chloroplast/rice/test/image"
test_json_annot_path = "./dataset/chloroplast/rice_test.json"
```

#### 3.1.3 Optional Training Adjustments
Tune hyperparameters based on your dataset size/hardware:
```python
# Training iterations (default=200; recommend 1000-2000 for 1000+ images)
cfg.SOLVER.MAX_ITER = 200

# Batch size (single GPU: 16GB→2, 24GB→4)
cfg.SOLVER.IMS_PER_BATCH = 2

# Checkpoint save interval (save model every N iterations)
cfg.SOLVER.CHECKPOINT_PERIOD = 200

# Pretrained weights (leave empty to train from scratch)
PRETRAINED_WEIGHTS_PATH = "./chlMamba_pretrained.pth"
```

### 3.2 Start Training
Run the training script in your terminal (ensure you are in the folder containing `train.py`):
```bash
python train.py
```
- **Resume Training**: Automatically resumes from the latest checkpoint in the output directory (no code changes needed)
- **Force Scratch Training**: Modify `resume_or_load(resume=True)` to `resume_or_load(resume=False)` in `train.py`

### 3.3 Training Outputs
Training results are saved to version-specific directories (same level as `train.py`):
```
your_project/
├── train.py
├── evaluate.py
├── dataset/
└── output/
    └── chloroplast_seg_chlMamba_b/  # For "b" version
        ├── OD_cfg_chlMamba_b_fpn.pickle  # Saved training config (required for inference)
        ├── model_00200.pth  # Intermediate checkpoint (iteration 200)
        └── model_final.pth  # Final trained model (primary for inference)
```

## 4. Inference with `evaluate.py` (Independent Script)
### 4.1 Script Overview
`evaluate.py` is a standalone file for:
- Loading trained chlMamba models
- Running segmentation prediction on single/multiple images
- Saving visualization (overlayed segmentation) and binary mask outputs

### 4.2 Basic Usage
#### 4.2.1 Run Inference on Single Image (Sibling Dataset Example)
If testing images are in the sibling `dataset` folder:
```bash
# Auto-detect model/config by version (recommended)
python evaluate.py --version b --img_path ./dataset/chloroplast/rice/test/image/sample_test.jpg

# Specify custom model/config paths
python evaluate.py --version t --img_path ./dataset/chloroplast/rice/test/image/sample_test.jpg \
  --model_path ./output/chloroplast_seg_chlMamba_t_result/model_final.pth \
  --cfg_path ./OD_cfg_chlMamba_t_fpn_result.pickle
```

#### 4.2.2 Run Inference on Image Directory
```bash
# Inference on all test images in the sibling dataset folder
python evaluate.py --version s --img_path ./dataset/chloroplast/rice/test/image/
```

### 4.3 Key Command-Line Arguments
| Argument | Description | Required | Example (Sibling Dataset) |
|----------|-------------|----------|---------------------------|
| `--version` | chlMamba model version (t/s/b) | Yes | `--version b` |
| `--img_path` | Path to input image/file directory | Yes | `--img_path ./dataset/chloroplast/rice/test/image/sample.jpg` |
| `--model_path` | Path to trained model checkpoint (auto-detected if empty) | No | `--model_path ./output/.../model_final.pth` |
| `--cfg_path` | Path to saved config file (auto-detected if empty) | No | `--cfg_path ./OD_cfg_chlMamba_s_fpn.pickle` |

### 4.4 Inference Outputs
All results are saved to a version-specific directory (same level as `train.py`, auto-created):
```
your_project/
├── train.py
├── evaluate.py
├── dataset/
├── output/
└── inference_results_b/  # For "b" version
    ├── vis_sample_test.jpg  # Original image + segmentation overlay
    └── mask_sample_test.jpg # Binary mask (white = chloroplast, black = background)
```
- **Visualization File (`vis_*.jpg`)**: Segmentation results overlaid on the original image for quick inspection
- **Binary Mask (`mask_*.jpg`)**: 8-bit grayscale mask (255 = chloroplast region, 0 = background)

### 4.5 Adjust Prediction Confidence (Optional)
Modify the confidence threshold in `evaluate.py` to tune precision/recall:
```python
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Default: 0.5
# Higher value (e.g., 0.7) = stricter prediction (higher precision, lower recall)
# Lower value (e.g., 0.3) = more predictions (lower precision, higher recall)
```

## 5. Key Features
### 5.1 Model Version Comparison
| Model Version | Parameters | GPU Memory Requirement | Training Speed | Accuracy Expectation |
|---------------|------------|------------------------|----------------|----------------------|
| chlMamba-T  | ≈51.35M    | ≥12GB                  | Fastest        | Basic accuracy       |
| chlMamba-S  | ≈67.6M     | ≥16GB                  | Moderate       | Balanced accuracy    |
| chlMamba-B  | ≈109.14M   | ≥24GB                  | Slowest        | Highest accuracy     |

### 5.2 Resume Training
- Automatically resumes from the latest checkpoint if training is interrupted (e.g., power loss, manual stop)
- No additional configuration needed—simply re-run `python train.py`

## 6. Troubleshooting
### 6.1 Dataset Registration Failure
- Error: `Dataset 'LP_train' is not registered`
- Solutions:
  1. Verify the relative path (ensure `./dataset/...` points to the correct folder—check for typos like `datasets` vs `dataset`)
  2. Validate `rice_train.json` is a valid COCO-format file (use the `to_coco.py` from the Kaggle dataset to convert annotations if needed)
  3. Remove Chinese characters/spaces from dataset paths

### 6.2 "File Not Found" for Dataset
- Error: `FileNotFoundError: [Errno 2] No such file or directory: './dataset/chloroplast/rice_train.json'`
- Solutions:
  1. Confirm the `dataset` folder is **exactly at the same level** as `train.py` (not nested)
  2. Use absolute paths for debugging (e.g., `/home/user/your_project/dataset/chloroplast/rice_train.json`)
  3. Check folder/file names (case-sensitive: `Image` vs `image`, `Rice_train.json` vs `rice_train.json`)

### 6.3 GPU Out of Memory (OOM)
- Error: `CUDA out of memory`
- Solutions:
  1. Reduce batch size: Set `cfg.SOLVER.IMS_PER_BATCH = 1` in `train.py`
  2. Switch to a smaller model version (e.g., from "b" to "t")
  3. Reduce input image resolution: Modify `cfg.INPUT.MIN_SIZE_TRAIN` (e.g., `(512, 640)`)

### 6.4 Inference: Model/Config File Not Found
- Error: `FileNotFoundError: Model file not found`
- Solutions:
  1. Confirm the model version matches (`--version` argument)
  2. Check the `output/` folder for `model_final.pth` and config pickle file
  3. Specify absolute paths for `--model_path` and `--cfg_path` if auto-detection fails

### 6.5 Slow Training Speed
- Symptom: GPU utilization <50%, training speed <10 iterations/second
- Solutions:
  1. Adjust `cfg.DATALOADER.NUM_WORKERS` (set to `CPU cores // 2`, e.g., 8 for 16-core CPU)
  2. Move the `dataset` folder to an SSD (reduces image loading latency)
  3. Close background applications to free GPU/CPU resources

## 7. Notes
1. `train.py` only supports single-GPU training. For multi-GPU training, modify `cfg.SOLVER.IMS_PER_BATCH` and configure a distributed training environment.
2. Monitor GPU utilization with `nvidia-smi` during training—consistent low utilization (<30%) indicates dataset loading/parameter issues.
3. Minimum recommended dataset size: 500 annotated images (use data augmentation to avoid overfitting for smaller datasets).
4. `evaluate.py` is fully independent of `train.py`—it only requires a trained model checkpoint and config file (no training dependencies needed).
5. Binary masks from `evaluate.py` can be used for quantitative analysis (e.g., chloroplast area calculation) with OpenCV/Pillow.
6. Annotation Conversion: If the Kaggle dataset annotations are not in COCO format, run the provided `to_coco.py` to generate `rice_train.json` and `rice_test.json` before training.