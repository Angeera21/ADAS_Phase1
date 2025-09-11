#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import cv2

COLORS = {
    'high': (0, 0, 255),
    'low': (0, 165, 255),
    'safe': (0, 255, 0)
}


def draw_box(img, box, label, score=None):
    c = COLORS.get(label, (255, 255, 255))
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
    txt = f"{label}"
    if score is not None:
        txt += f" {score:.2f}"
    cv2.putText(img, txt, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    return img

