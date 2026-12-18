"""Step 3: build the calibration image folder with exactly the board preprocessing.

usage: python3 make_calib_images.py <image_list_or_dir> <out_dir> [--crop L,T,R,B] [--limit N]
CULane frames (1640x590): crop img[270:590, 0:1640] -> resize 800x320 (cv2.INTER_LINEAR) -> save PNG (BGR as read by cv2).
For another camera pass its own crop box (the lane/horizon region), e.g. --crop 0,400,1280,720 for a 1280x720 frame.
The compiler applies (x - mean) * scale itself (see the YAML), so the images stay raw uint8.
"""
import argparse
import glob
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('out')
ap.add_argument('--crop', default='0,270,1640,590')
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
l, t, r, b = (int(v) for v in a.crop.split(','))
files = [p.strip() for p in open(a.src)] if os.path.isfile(a.src) else sorted(glob.glob(os.path.join(a.src, '**', '*.jpg'), recursive=True))
os.makedirs(a.out, exist_ok=True)
n = 0
for p in files:
    img = cv2.imread(p)
    if img is None:
        continue
    cv2.imwrite(os.path.join(a.out, f'{n:05d}.png'), cv2.resize(img[t:b, l:r], (800, 320), interpolation=cv2.INTER_LINEAR))
    n += 1
    if a.limit and n >= a.limit:
        break
print(f'wrote {n} images to {a.out}')
