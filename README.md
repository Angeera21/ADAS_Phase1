# Overview
This project implements a **semi-supervised pipeline** for camera-only collision risk detection.  
It combines **self-supervised learning (SimCLR)**, **pseudo-labeling (YOLOv8)**, and a **classical detector (Faster R-CNN + FPN)** to identify objects and estimate collision risk using bounding-box dynamics (area growth + TTC proxy).

# Pipeline Summary
1. Pretrain ResNet18 encoder with SimCLR on unlabeled BDD100K images.  
2. Generate pseudo-labels using YOLOv8, export to COCO JSON.  
3. Train Faster R-CNN with SSL-pretrained backbone on pseudo-labeled dataset.  
4. Evaluate trained detector with COCO metrics (`pipeline/evaluate_fasterrcnn.ipynb`).  
5. Run inference + risk estimation using bbox area growth and TTC proxy.  
6. Prepare for deployment by experimenting with lightweight student models (e.g., MobileNet-SSD).

# Project Structure
self-supervised/
pretrain_ssl.ipynb
finetune_ssl.ipynb

models/
simclr_resnet18_fpn.py

detection/
fasterrcnn_with_ssl_backbone.py
train_pseudolabels.py
yolo_pseudolabel_export.ipynb

risk/
collision_warning.py

pipeline/
run_inference.ipynb
evaluate_fasterrcnn.ipynb # evaluation + COCO metrics

analysis/
bbox_logger.py
bbox_growth_plot.py

utils/
viz.py


# Data & Models (Not Tracked in Git)
Some files are too large for Git and are excluded via `.gitignore`.  
You need to manually place them in the following folders:

- **`data/`** → Training/validation datasets (e.g., BDD100K images, COCO annotations).  
- **`videos/`** → Test driving clips for inference.  
- **`weights/` or `checkpoints/`** → Pretrained YOLOv8 weights, SSL-pretrained ResNet18 checkpoints, trained Faster R-CNN models.  

Each folder contains a `README.md` placeholder describing expected content.

# Outcome (Current Evaluation)
- The Faster R-CNN detector with SSL-pretrained backbone **successfully detects objects** in driving scenarios.  
- Bounding boxes are being drawn correctly, but the model is currently **a little too sensitive** (detecting extra objects).  
- Training was limited to **50 epochs** due to resource constraints, which is quite low for Faster R-CNN.  
  (Typically 100–300+ epochs are required for stable convergence on detection tasks).  
- As a result, detections work, but the model is not yet optimized for precision.

Example issues observed:
- Multiple overlapping boxes on the same object.  
- Some low-confidence detections slipping through due to limited training.  

# Future Improvements
1. **Longer Training**  
   - Retrain Faster R-CNN for more epochs (100–300) to improve stability.  
   - Consider mixed precision + gradient accumulation to fit longer runs on limited GPU.  

2. **Risk Estimation via Neural Network**  
   - Replace heuristic area-growth + TTC proxy with a small NN (`RiskNet`).  
   - Input: temporal features (bbox growth, relative velocity, SSL embeddings).  
   - Output: **risk level classification (Green / Yellow / Red)**.  

3. **Better Post-processing**  
   - Tune NMS and confidence thresholds to reduce duplicate/extra boxes.  
   - Use soft-NMS or class-wise NMS for cleaner predictions.  

4. **Dataset Expansion**  
   - Train on larger subsets of BDD100K or similar datasets.  
   - Manually validate a small ground-truth set for cleaner evaluation.  

5. **Lightweight Deployment**  
   - Distill Faster R-CNN into **MobileNet-SSD** or **YOLOv8n** for real-time inference.  
   - Optimize with **ONNX → TensorRT / TFLite** for deployment on edge devices.  
   - Apply quantization to speed up execution further.  
