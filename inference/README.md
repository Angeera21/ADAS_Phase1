# Workflow Across Multiple Videos
A pre-trained YOLOv8 model (like yolov8n.pt) is used for inference. No retraining is required unless we want to improve accuracy for specific classes.

# In inference/run_inference.py, we can:

1. Pass one or multiple videos from the videos/ folder.

2. Loop over them and apply YOLOv8 for object detection.

3. Store each output in a separate folder under runs/.

# Then:

1. bbox_logger.py logs detections frame-by-frame.

2. collision_warning.py reads those logs and decides if an object poses risk (e.g., sudden growth of bounding box area or consistent lateral motion).

3. If needed, bbox_growth_plot.py can visualize risk patterns (e.g., plotting area growth).