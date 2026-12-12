"""Side-by-side demo (slowed to 10 fps, each clip played 3 times): one clip where the method helps, one where it fails."""
import glob, os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
P = [('Input', 'Input'), ('Retinexformer (ours)', 'Retinexformer'), ('FT v4 p25 + TF0.5', 'Ours v3 (final)'), ('GT', 'Normal-light reference')]
C = [('MVI_0906', 'Lamps are repaired, flicker reduced'), ('pair19', 'Indoor: no lamp streak; slightly greyer and softer than Retinexformer')]
out = f'{ROOT}/figs/video_demo.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x1080', '-r', '10', '-i', '-',
                       '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
for c, cap in C:
    n = len(glob.glob(f'{ROOT}/results/video/Input/{c}/*.png'))
    for i in list(range(n)) * 3:
        f = np.zeros((1080, 1920, 3), np.uint8)
        cv2.putText(f, cap, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        for k, (d, t) in enumerate(P):
            im = cv2.imread(f'{ROOT}/results/video/{d}/{c}/{i:03d}.png')
            cv2.rectangle(im, (0, 0), (22 * len(t) + 10, 48), (0, 0, 0), -1)
            cv2.putText(im, t, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            y, x = 56 + 512 * (k // 2), 960 * (k % 2); f[y:y + 512, x:x + 960] = im
        ff.stdin.write(f.tobytes())
ff.stdin.close(); assert ff.wait() == 0
M = [('Input', 'Input'), ('Retinexformer (ours)', 'Retinexformer'), ('Retinexformer (ours) + blend', 'Retinexformer + blend'), ('FT mixed v2', 'Ours v2'), ('FT v4 p25 + TF0.5', 'Ours v3 (final)'), ('GT', 'Reference')]
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 6, figsize=(24, 4.7))
for i, (c, _) in enumerate(C):
    for j, (d, t) in enumerate(M):
        ax[i, j].imshow(cv2.imread(f'{ROOT}/results/video/{d}/{c}/000.png')[..., ::-1]); ax[i, j].axis('off')
        if i == 0: ax[i, j].set_title(t, fontsize=14)
plt.subplots_adjust(0.003, 0.003, 0.997, 0.93, 0.015, 0.02); fig.savefig(f'{ROOT}/figs/video_comparison.jpg', dpi=110)
