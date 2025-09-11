#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import math

def risk_level(box, img_w, img_h, center_ratio=0.4, area_close=0.10, area_near=0.04):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    area = (w * h) / float(img_w * img_h)

    # Center corridor
    cx1 = img_w * (0.5 - center_ratio/2)
    cx2 = img_w * (0.5 + center_ratio/2)
    in_path = (x1 < cx2) and (x2 > cx1)

    if area >= area_close and in_path:
        return 'high'
    if area >= area_near:
        return 'low'
    return 'safe'


def ttc_proxy(prev_area, curr_area, fps):
    # crude TTC proxy based on area growth rate
    if prev_area <= 0 or curr_area <= prev_area:
        return math.inf
    rate = (curr_area - prev_area) * fps
    return 1.0 / rate


def assess_risk(boxes, img_w, img_h, prev_areas=None, fps=30):
    """
    Assess risk for a list of bounding boxes.
    Args:
        boxes: list of [x1, y1, x2, y2]
        img_w, img_h: image dimensions
        prev_areas: optional dict {idx: area} from previous frame
        fps: frames per second for TTC proxy
    Returns:
        risks: list of dicts per box with 'risk', 'area', 'ttc'
    """
    results = []
    for i, box in enumerate(boxes):
        risk = risk_level(box, img_w, img_h)
        w = box[2] - box[0]
        h = box[3] - box[1]
        area = (w * h) / float(img_w * img_h)

        ttc = None
        if prev_areas is not None and i in prev_areas:
            ttc = ttc_proxy(prev_areas[i], area, fps)

        results.append({
            "risk": risk,
            "area": area,
            "ttc": ttc
        })
    return results

