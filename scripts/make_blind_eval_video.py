"""Blind video evaluation: the 8 final-half SDSD clips, 4 methods shuffled per clip (A-D) next to the input.
Writes looping MP4s (10 fps) to blind_eval_v3/videos/ and the key outside the pack."""
import csv, glob, json, os, random, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
M = ['Retinexformer (ours)', 'Retinexformer (ours) + TF0.5', 'Retinexformer (ours) + blend', 'FT v4 p25 + TF0.5']
out, key = f'{ROOT}/blind_eval_v3/videos', f'{ROOT}/blind_eval_v3_video_key_DO_NOT_OPEN.csv'
if os.path.exists(key): sys.exit('key already exists; not overwriting')
os.makedirs(out)
S = json.load(open(f'{ROOT}/results/sdsd_split.json'))['final']; clips = S['indoor'] + S['outdoor']
rng = random.SystemRandom(); rng.shuffle(clips); K = [['clip', 'sdsd_clip', 'A', 'B', 'C', 'D']]
W, H = 640, 342
def tile(im, t):
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (34 * len(t) + 14, 50), (0, 0, 0), -1)
    cv2.putText(im, t, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA); return im
for i, c in enumerate(clips, 1):
    o = rng.sample(M, 4); K.append([f'{i:02d}', c] + o)
    n = len(glob.glob(f'{ROOT}/results/video/Input/{c}/*.png'))
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{3*W}x{2*H}', '-r', '10', '-i', '-',
                           '-c:v', 'libx264', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', f'{out}/clip_{i:02d}.mp4'], stdin=subprocess.PIPE)
    for k in range(n):
        T = [tile(cv2.imread(f'{ROOT}/results/video/{d}/{c}/{k:03d}.png'), t) for d, t in zip(['Input'] + o, ['Input', 'A', 'B', 'C', 'D'])]
        blank = np.full((H, W, 3), 24, np.uint8); cv2.putText(blank, f'Clip {i:02d}', (190, 190), cv2.FONT_HERSHEY_SIMPLEX, 2, (220, 220, 220), 3, cv2.LINE_AA)
        f = np.vstack([np.hstack(T[:3]), np.hstack(T[3:] + [blank])]); ff.stdin.write(f.tobytes())
    ff.stdin.close(); assert ff.wait() == 0
csv.writer(open(key, 'w')).writerows(K)
