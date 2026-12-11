"""Blind visual evaluation pack: random photos, 4 methods shuffled per photo. The key is written outside the pack."""
import csv, json, os, random, sys
import cv2, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
M = ['Zero-DCE (ours)', 'Retinexformer (ours)', 'Retinexformer (ours) + blend', 'FT mixed v2']
out, key = f'{ROOT}/blind_eval_v2', f'{ROOT}/blind_eval_v2_key_DO_NOT_OPEN.csv'
if os.path.exists(key): sys.exit('key already exists; not overwriting')
os.makedirs(f'{out}/images')
photos = sorted(json.load(open(f'{ROOT}/results/mixed_metrics.json'))['Input']['real'])  # photos with >= 2% bright pixels
rng = random.SystemRandom(); pick = rng.sample(photos, 20); K = [['photo', 'file', 'A', 'B', 'C', 'D']]
for i, p in enumerate(pick, 1):
    f = p.replace('/', '_').rsplit('.', 1)[0]; o = rng.sample(M, 4); K.append([f'{i:02d}', p] + o)
    ims = [cv2.imread(f'{ROOT}/results/mixed/{m}/{f}.png')[..., ::-1] for m in ['Input'] + o]
    h, w = ims[0].shape[:2]
    fig, ax = plt.subplots(2, 3, figsize=(21, 14 * h / w + 1.6)); ax = ax.ravel()
    for a, im, t in zip(ax, ims, ['Input', 'A', 'B', 'C', 'D']): a.imshow(im); a.set_title(t, fontsize=24)
    for a in ax: a.axis('off')
    ax[5].text(.5, .5, f'Photo {i:02d}', ha='center', va='center', fontsize=36)
    plt.tight_layout(); fig.savefig(f'{out}/images/photo_{i:02d}.jpg', dpi=110); plt.close()
csv.writer(open(key, 'w')).writerows(K)
for r in (1, 2, 3):
    w = csv.writer(open(f'{out}/scores_rater{r}.csv', 'w'))
    w.writerow(['photo', 'option', 'bright_areas_1to5', 'dark_areas_1to5', 'naturalness_1to5', 'best_of_four_x'])
    w.writerows([f'{i:02d}', c, '', '', '', ''] for i in range(1, 21) for c in 'ABCD')
open(f'{out}/INSTRUCTIONS.txt', 'w').write("""Blind visual evaluation (about 30-40 minutes per person)

1. Open images/photo_01.jpg to photo_20.jpg. Each shows the input and four results, A-D. The order changes for every photo.
2. Fill in your own scores_raterN.csv. Score every option from 1 (worst) to 5 (best):
   - bright_areas: are sky, lamps and windows free of colour shifts, blotches and lost detail?
   - dark_areas: are dark parts clearly visible, without strong noise?
   - naturalness: does it look like a normal photo? Check for halos where bright and dark areas meet.
3. For each photo, put x in best_of_four_x for the single best option.
Work alone and do not discuss scores until all three people have finished.
""")
