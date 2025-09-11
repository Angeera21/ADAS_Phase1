#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import csv
import matplotlib.pyplot as plt

def plot_area(csv_path, out_png):
    frames = []
    max_area = []
    with open(csv_path, 'r') as f:
        r = csv.DictReader(f)
        cur_f = -1
        cur_max = 0
        for row in r:
            fno = int(row['frame'])
            area = float(row['area_norm'])
            if fno != cur_f:
                if cur_f >= 0:
                    frames.append(cur_f)
                    max_area.append(cur_max)
                cur_f = fno
                cur_max = area
            else:
                cur_max = max(cur_max, area)
        if cur_f >= 0:
            frames.append(cur_f)
            max_area.append(cur_max)
    plt.figure()
    plt.plot(frames, max_area)
    plt.xlabel('Frame')
    plt.ylabel('Max bbox area (normalized)')
    plt.title('Approach trend')
    plt.savefig(out_png, bbox_inches='tight')
    print('Saved', out_png)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    plot_area(args.csv, args.out)

