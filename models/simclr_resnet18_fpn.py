#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# simclr_resnet18_fpn.py

import os
import torch
import torch.nn as nn
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

class SimCLRResNet18FPN(nn.Module):
    """
    ResNet18 backbone with FPN, optionally loaded with SSL (SimCLR) weights.
    Compatible with torchvision FasterRCNN.
    """
    def __init__(self, ssl_checkpoint=None, trainable_layers=3):
        super().__init__()

        # Build ResNet18 + FPN backbone
        # pretrained=False because we'll load SSL weights
        self.backbone = resnet_fpn_backbone(
            backbone_name="resnet18",
            pretrained=False,
            trainable_layers=trainable_layers
        )

        # Load SSL checkpoint if provided
        if ssl_checkpoint is not None and os.path.exists(ssl_checkpoint):
            print(f"Loading SSL weights from {ssl_checkpoint}")
            state_dict = torch.load(ssl_checkpoint, map_location="cpu")
            
            # If checkpoint has 'state_dict' key, use it
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']

            # Filter out only backbone weights (ignore projector/fc)
            filtered_dict = {}
            for k, v in state_dict.items():
                if k.startswith("backbone") or k.startswith("encoder") or k.startswith("body"):
                    new_k = k.replace("backbone.", "").replace("encoder.", "").replace("body.", "")
                    filtered_dict[new_k] = v

            # Load weights strictly=False to avoid missing head keys
            missing, unexpected = self.backbone.body.load_state_dict(filtered_dict, strict=False)
            print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
        else:
            print("No SSL checkpoint loaded, using random init.")

    @property
    def out_channels(self):
        return self.backbone.out_channels

    def forward(self, x):
        return self.backbone(x)


# In[ ]:




