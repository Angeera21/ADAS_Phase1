#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import csv, sys, os, torch, cv2
from detection.fasterrcnn_with_ssl_backbone import build_model, load_checkpoint
from models.simclr_resnet18_fpn import SimCLRResNet18FPN

# Dynamically add the project root to sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname("Camera_Only_ADAS"), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

def log_bboxes(video_path, det_ckpt, ssl_ckpt, out_csv, score_thresh=0.4, device='cuda'):

    backbone = SimCLRResNet18FPN(ssl_checkpoint=ssl_ckpt, trainable_layers=0)
    model = build_model(backbone)
    load_checkpoint(model, det_ckpt)
    model.eval().to(device)

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    with open(out_csv, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['frame','label','score','x1','y1','x2','y2','area_norm'])
        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_t = torch.as_tensor(rgb).permute(2,0,1).float() / 255.0
            with torch.no_grad():
                preds = model([img_t.to(device)])
            det = preds[0]
            boxes = det['boxes'].detach().cpu().numpy()
            scores = det['scores'].detach().cpu().numpy()
            labels = det['labels'].detach().cpu().numpy()
            for b, s, l in zip(boxes, scores, labels):
                if s < score_thresh: continue
                x1, y1, x2, y2 = b
                area = (x2-x1)*(y2-y1)/(w*h)
                wr.writerow([frame_id, int(l), float(s), x1, y1, x2, y2, area])
            frame_id += 1
    cap.release()
    print('Wrote', out_csv)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--det_ckpt', required=True)
    ap.add_argument('--ssl_ckpt', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--score_thresh', type=float, default=0.4)
    args = ap.parse_args()
    log_bboxes(args.video, args.det_ckpt, args.ssl_ckpt, args.out_csv, args.score_thresh, args.device)

