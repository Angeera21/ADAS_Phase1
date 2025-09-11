#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# train_pseudolabels.py
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from torchvision import transforms as T

class CocoLike(Dataset):
    """
    Minimal COCO-like dataset for PyTorch Faster-RCNN training.
    Expects:
        - images_dir: folder containing images
        - coco_json: COCO-format annotation file
    """
    def __init__(self, images_dir, coco_json, transforms=None):
        self.images_dir = images_dir

        # Default transform: convert to tensor
        if transforms is None:
            self.transforms = T.ToTensor()
        else:
            self.transforms = transforms

        # Load COCO JSON
        with open(coco_json, "r") as f:
            data = json.load(f)

        # Map image_id -> file_name
        self.id2file = {img["id"]: img["file_name"] for img in data["images"]}
        
        # Map image_id -> annotations
        self.img2anns = {}
        for ann in data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.img2anns:
                self.img2anns[img_id] = []
            self.img2anns[img_id].append(ann)

        # Keep list of image IDs
        self.ids = list(self.id2file.keys())

        # Map category_id -> 1-based index (Faster-RCNN expects 1..N)
        self.cat_ids = {cat["id"]: i for i, cat in enumerate(data["categories"], 1)}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_path = os.path.join(self.images_dir, self.id2file[img_id])
        img = Image.open(img_path).convert("RGB")

        # Build target
        anns = self.img2anns.get(img_id, [])
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id])
        }

        # Always convert img to tensor
        img = self.transforms(img)

        return img, target

