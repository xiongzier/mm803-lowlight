# Part 2: fixing bright regions in mixed-exposure scenes

**Use this page as the only source of numbers for the slides and the report.** Final method: **Ours v2**. This page replaces the earlier version, which only had v1.

## The gap

Supervised models trained on LOL-v1 only see uniformly dark inputs. In photos that mix dark and bright areas, Retinexformer turns skies and lamps yellow or brown.

This failure is **not our discovery**: [arXiv:2511.15496](https://arxiv.org/abs/2511.15496) reports that LOL-v1-trained Retinexformer oversaturates skies, and addresses it with a new multi-intensity dataset. Please read and cite it. Our question is narrower: *can it be fixed using only the existing LOL-v1 pairs, with no new data and no change to the network?* We have only done a quick search, so the literature survey must check whether this has been done before.

## Our method

1. Take an ordinary LOL training pair: dark input and well-lit target.
2. Draw a smooth random mask, and brighten the target inside it by a random gain of 1-2.5.
3. Inside the mask, use the brightened target as the input too, so the network learns to leave it unchanged. Elsewhere keep the real dark input.
4. **v2 only:** do step 3 only where the target is really bright (a smooth step on blurred brightness, from 0.35 to 0.65). Dark pixels always come from the dark capture.
5. Apply this to 50% of training crops and fine-tune our Retinexformer for 30,000 iterations (28 minutes on one RTX 4080 SUPER).

**Why v2?** We tested v1 on video and saw cloudy blotches that flicker on dark walls. We suspected that v1's training data sent a mixed message: some dark pixels had to be brightened and others left alone. Step 4 removes that conflict. It helped on photos, but only partly on video, so the conflict is at most part of the cause.

## Results on images

| Method | LOL-v1 PSNR | LOL-Mix PSNR | LOL-Mix dark area | LOL-Mix bright area | LOL-Mix SSIM | Real photos: damaged bright pixels |
|---|---|---|---|---|---|---|
| Zero-DCE (our training) | 17.02 | 15.50 | 16.89 | 15.33 | 0.627 | 4.1% |
| Retinexformer (official weights) | 25.17 | 11.50 | 18.52 | 6.76 | 0.653 | 56.5% |
| Retinexformer (our training) | 23.27 | 11.97 | 18.99 | 7.22 | 0.658 | 60.9% |
| Control: fine-tuned without mixing | 23.54 | 11.33 | 19.10 | 6.58 | 0.650 | 52.9% |
| Retinexformer + blend, first settings | 23.27 | 15.26 | 18.98 | 13.22 | 0.760 | 0.1% |
| Retinexformer + blend, tuned on the test set | 21.50 | 17.79 | – | – | – | – |
| Ours v1 | 22.65 | **18.82** | 18.31 | **23.70** | 0.802 | 0.0% |
| **Ours v2 (final)** | 23.10 | 18.31 | **20.85** | 16.45 | **0.811** | 0.0% |

PSNR in dB, higher is better. "Dark area" and "bright area" are averages of per-image PSNR in each region.

Why v2 is final although v1 scores 0.5 dB higher on LOL-Mix: v2 loses less on LOL-v1, restores dark areas better, has weaker dark halos, and brightens dark parts of real photos more (mean brightness 0.322, against 0.244 for v1 and 0.276 for the original).

![PSNR](figs/mixed_psnr.png)
![Comparison](figs/mixed_comparison.jpg)

The examples in the second figure were chosen to show the failure. They are not a random sample. The blend column uses the first (untuned) settings.

## Results on video

Every method runs frame by frame. **No model was trained on video.** Data: the 16 official SDSD test clips (6 indoor, 10 outdoor, 26-31 frames each, 960 x 512).

| Method | Indoor PSNR | Indoor flicker | Outdoor PSNR | Outdoor flicker | Damaged bright pixels |
|---|---|---|---|---|---|
| Zero-DCE (our training) | 19.11 | 8.05 | 12.16 | 8.97 | 2.0% |
| Retinexformer (official weights) | 20.78 | **4.41** | 13.54 | 5.53 | 76.1% |
| Retinexformer (our training) | 22.60 | 4.79 | 14.24 | **5.34** | 90.4% |
| Control: fine-tuned without mixing | **23.54** | 4.63 | 14.54 | 5.35 | 87.2% |
| Retinexformer + blend, first settings | 22.48 | 4.83 | 14.26 | **5.34** | 10.0% |
| Ours v1 | 16.89 | 9.28 | **17.60** | 9.27 | 5.9% |
| **Ours v2 (final)** | 18.47 | 8.33 | 14.45 | 6.67 | **1.7%** |
| Normal-light reference | – | 1.41 | – | 5.32 | 2.8% |

Flicker: average change between neighbouring frames after motion compensation, as a percentage of mean output brightness. Lower is better.

**The fix for bright regions carries over to video, but overall video quality does not.** v2 repairs lamps (90.4% to 1.7% damaged), but indoor PSNR drops by 4.1 dB and indoor flicker rises from 4.79 to 8.33. On these clips the simple blend is the better overall choice.

Do not use outdoor PSNR to rank methods. The outdoor references are dark themselves (the unprocessed input scores 19.59 dB), so darker outputs score higher.

![Video](figs/video_comparison.jpg)

Demo for the slides: [`figs/video_demo.mp4`](figs/video_demo.mp4). It shows one success and one failure, slowed down to 10 fps, with each clip played three times.

## What the tests are

- **LOL-v1**: the 15 standard test pairs.
- **LOL-Mix**: our synthetic test set with ground truth. 15 LOL test pairs x 3 bright-region shapes x 3 gains = 135 images. The shapes are sharp-edged (top band, ellipse, rectangle), unlike the smooth random masks used in training.
- **Real photos**: 84 of the 128 DICM/LIME/MEF/NPE/VV photos, those with at least 2% bright pixels. A bright pixel counts as damaged if its colour shifts by more than 20 in Lab a/b, or its brightness drops by more than 0.1. We set these thresholds before seeing results.
- **Control**: the same fine-tuning without mixing. It shows that the gain comes from the mixing, not from extra training.
- **Blend**: a training-free alternative that pastes the input back where it is already bright. The tuned row uses the best of 72 settings chosen on LOL-Mix itself, so it is a best case for this baseline.

## What we can and cannot say

**Supported**
- v2 raises LOL-Mix PSNR by 6.3 dB over the model we started from and by 7.0 dB over the control. It beats both on all 15 test scenes.
- The cost on LOL-v1 is small: 0.2 dB below the starting model, 0.4 dB below the control.
- v2 beats the best-tuned blend by 0.5 dB on LOL-Mix and by 1.6 dB on LOL-v1.
- Photos where more than 5% of bright pixels are damaged: 84 of 84 before, 0 of 84 with v2.
- It needs no new data and no change to the network.

**Limitations: these must be in the report**
- On indoor video, v2 is clearly worse than the original model, with blotches and more flicker.
- v2 was designed after seeing v1 fail on SDSD, so SDSD is not a fully unseen test for v2.
- Bright detail can be washed out: in the church photo most of the cloud texture is lost. The damage metric misses this because it only counts colour shifts and darkening.
- Faint dark edges remain where bright and dark areas meet.
- One training run per setting and only 15 LOL test scenes. The 0.5 dB lead over the tuned blend is small.
- LOL-Mix is synthetic and built on the same idea as our training data, so it favours our method. The real-photo metric uses the input as reference, so it rewards leaving bright areas unchanged.
- The SDSD clips last about one second, move slowly and contain few bright pixels.

**Do not say**
- "State of the art", or "better than Retinexformer" without adding "on mixed-exposure images".
- That we discovered the bright-sky failure.
- That we propose a video enhancement method, or that we improve video quality or stability.

## Reproduce

Needs part 1's final checkpoint at `Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth`. For video, unpack the SDSD `indoor_static_np` and `outdoor_static_np` archives linked in the Retinexformer README into `data/SDSD/`.

```bash
cd Retinexformer
for c in FT_control FT_mixed FT_mixed_v2; do PYTHONPATH=. python basicsr/train.py --opt Options/$c.yml; done
cd ..
E=Retinexformer/experiments
A=("FT control=rf:$E/FT_control/models/net_g_30000.pth" "FT mixed=rf:$E/FT_mixed/models/net_g_30000.pth" "FT mixed v2=rf:$E/FT_mixed_v2/models/net_g_30000.pth")
python scripts/eval_mixed.py "${A[@]}"
python scripts/eval_video.py "${A[@]}"
python scripts/blend_sweep.py
python scripts/make_mixed_figs.py
python scripts/make_video_demo.py
```
