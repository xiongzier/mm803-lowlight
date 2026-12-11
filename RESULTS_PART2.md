# Part 2: fixing bright regions in mixed-exposure scenes

**Use this page as the only source of numbers for the slides and the report.**

## The gap

Supervised models trained on LOL-v1 only see uniformly dark inputs. In photos that mix dark and bright areas, Retinexformer turns skies and lamps yellow or brown.

This failure is **not our discovery**: [arXiv:2511.15496](https://arxiv.org/abs/2511.15496) reports that LOL-v1-trained Retinexformer oversaturates skies, and addresses it with a new multi-intensity dataset. Please read and cite it. Our question is narrower: *can it be fixed using only the existing LOL-v1 pairs, with no new data and no change to the network?* We have only done a quick search, so the literature survey must check whether this has been done before.

## Our method

1. Take an ordinary LOL training pair: dark input and well-lit target.
2. Draw a smooth random mask for the bright region.
3. Inside the mask, set the input equal to the target, brightened by a random gain of 1-2.5 so that it can reach near-white. Outside it, keep the real dark input.
4. Apply this to 50% of training crops and fine-tune our Retinexformer for 30,000 iterations (28 minutes on one RTX 4080 SUPER).

The network learns to brighten dark areas **and** leave bright areas alone. Code: `patches/retinexformer-mixed-exposure.patch`; config: `configs/FT_mixed.yml`.

## Results

| Method | LOL-v1 PSNR | LOL-Mix PSNR | LOL-Mix dark area | LOL-Mix bright area | LOL-Mix SSIM | Real photos: damaged bright pixels |
|---|---|---|---|---|---|---|
| Zero-DCE (our training) | 17.02 | 15.50 | 16.89 | 15.33 | 0.627 | 4.1% |
| Retinexformer (official weights) | 25.17 | 11.50 | 18.52 | 6.76 | 0.653 | 56.5% |
| Retinexformer (our training) | 23.27 | 11.97 | 18.99 | 7.22 | 0.658 | 60.9% |
| Control: fine-tuned without mixing | **23.54** | 11.33 | **19.10** | 6.58 | 0.650 | 52.9% |
| Retinexformer + blend, first settings | 23.27 | 15.26 | 18.98 | 13.22 | 0.760 | 0.1% |
| Retinexformer + blend, tuned on the test set | 21.50 | 17.79 | – | – | – | – |
| **Ours: fine-tuned with mixing** | 22.65 | **18.82** | 18.31 | **23.70** | **0.802** | **0.0%** |

PSNR in dB, higher is better. "Dark area" and "bright area" are averages of per-image PSNR in each region.

![PSNR](figs/mixed_psnr.png)
![Comparison](figs/mixed_comparison.jpg)

The examples in the second figure were chosen to show the failure. They are not a random sample. The blend column uses the first (untuned) settings.

### What the tests are

- **LOL-v1**: the 15 standard test pairs.
- **LOL-Mix**: our synthetic test set with ground truth. 15 LOL test pairs x 3 bright-region shapes x 3 gains = 135 images. The shapes are sharp-edged (top band, ellipse, rectangle), unlike the smooth random masks used in training.
- **Real photos**: 84 of the 128 DICM/LIME/MEF/NPE/VV photos, those with at least 2% bright pixels. A bright pixel counts as damaged if its colour shifts by more than 20 in Lab a/b, or its brightness drops by more than 0.1. We set these thresholds before seeing results.
- **Control**: the same fine-tuning without mixing. It shows that the gain comes from the mixing, not from extra training.
- **Blend**: a training-free alternative that pastes the input back where it is already bright. The tuned row uses the best of 72 settings chosen on LOL-Mix itself, so it is a best case for this baseline.

## What we can and cannot say

**Supported**
- Mixing raises LOL-Mix PSNR by 6.9 dB over the model we started from, and by 7.5 dB over the control. It beats the control on all 15 test scenes.
- It beats the best-tuned blend by 1.0 dB on LOL-Mix and by 1.2 dB on LOL-v1.
- It needs no new data and no change to the network.

**Costs and limitations: these must be in the report**
- LOL-v1 PSNR drops by 0.6 dB from the starting model, and by 0.9 dB from the control.
- It brightens dark parts of real photos slightly less (mean brightness 0.244, against 0.276 before). Backlit faces can stay dark.
- Dark halos can appear where bright and dark areas meet.
- Bright detail can be washed out: in the church photo (second row of the figure) most of the cloud texture is lost. The damage metric misses this because it only counts colour shifts and darkening, so 0.0% does not mean bright areas are perfect.
- One training run per setting and only 15 test scenes.
- LOL-Mix is synthetic and built on the same idea as our training data, so it favours our method. The real-photo metric uses the input as reference, so it rewards leaving bright areas unchanged, and it does not measure overall quality.

**Do not say**
- "State of the art", or "better than Retinexformer" without adding "on mixed-exposure scenes".
- That we discovered the bright-sky failure.
- That our method beats the blend by 3.6 dB. That compares against its untuned settings.
- Anything about video: no video experiments have been run.

## Reproduce

Needs part 1's final checkpoint at `Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth`.

```bash
cd Retinexformer
PYTHONPATH=. python basicsr/train.py --opt Options/FT_mixed.yml
PYTHONPATH=. python basicsr/train.py --opt Options/FT_control.yml
cd ..
E=Retinexformer/experiments
python scripts/eval_mixed.py "FT control=rf:$E/FT_control/models/net_g_30000.pth" "FT mixed=rf:$E/FT_mixed/models/net_g_30000.pth"
python scripts/blend_sweep.py
python scripts/make_mixed_figs.py
```
