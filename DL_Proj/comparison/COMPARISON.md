# Model comparison

| condition | FID | KID | grad-corr | SSIM | AP50 (real) | AP50 (+synth) | mAP (real) | mAP (+synth) |
|---|---|---|---|---|---|---|---|---|
| cut | 278.700 | 0.15966 | 0.1925 | 0.0419 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| sp_cut | 273.590 | 0.19534 | 0.4018 | 0.0417 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| cyclegan | 289.777 | 0.21093 | 0.5652 | -0.0122 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

_AP/mAP are on the untouched **real** target test split; '(real)' trains on real only, '(+synth)' adds composed synthetic threats from that condition._

_FID/KID compare generated source projections against the real target **test** split. That split is small (order 10^1 images), so treat absolute FID as indicative and read the **ranking** across conditions as the signal; gradient-correlation/SSIM measure how well structure is preserved._
