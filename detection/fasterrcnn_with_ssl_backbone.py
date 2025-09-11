#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# fasterrcnn_with_ssl_backbone.py

import torch
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from models.simclr_resnet18_fpn import SimCLRResNet18FPN

# Define your classes
CLASS_NAMES = ["__background__", "object"]  # num_classes = 2
NUM_CLASSES = len(CLASS_NAMES)

def build_model(backbone, num_classes=2):
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.rpn import AnchorGenerator

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
    )

    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator
    )

    return model

def save_checkpoint(model, path):
    torch.save({'model': model.state_dict(), 'classes': CLASS_NAMES}, path)

def load_checkpoint(model, path, strict=True):
    state = torch.load(path, map_location='cpu')
    model.load_state_dict(state['model'], strict=strict)
    return state.get('classes', None)

