# PocketKnife2 CT volume colorization - blur experiment

## Volume

- Source: `../pocketknife-images/PocketKnife2.vol`, raw little-endian float32, headerless.
- VGStudio grid `GridSize [308, 2186, 2265]` (X fastest); loaded as NumPy ZYX `(2265, 2186, 308)`.
- Raw data range -0.3351 .. 0.5662 (units are relative).
- Foreground threshold 0.02 (occupancy 0.075); crop bbox [[232, 22, 0], [2277, 2157, 309]] -> shape (2033, 2135, 308) (Z,Y,X); 8-voxel margin.
- Projections use parallel rays, unit spacing, and relative attenuation; the numbers below describe appearance and stability, not material identification or scanner color calibration.

## Reference palette (training X-rays)

- 52 knife regions from `Region_Colorization_exp/masks`: mean Lab L* 50.2, a* -7.9, b* -13.8, mean RGB (71, 126, 142), blue fraction 0.483, blue RGB (43, 101, 177).
- dE(ref) below is the Lab-plane distance to those mean a*, b* values.

## Blur

- Model-space: Gaussian on the packed 256x256 L channel (mask-normalized): sigmas [0.0, 0.5, 1.0, 2.0].
- Projection-space: Gaussian on the native-resolution gray projection (mask-normalized): sigmas [0.0, 1.0, 2.0, 4.0].
- Background is excluded from the blur so it does not leak into the knife (denominator clamped, outside forced to plate). The displayed brightness is the unblurred projection; only the color predictor sees the blurred input.

## Projections

- x_front: detector [2033, 2135], aspect 1.05; parallel rays along X (308-voxel axis); face view.
- y_side: detector [2033, 308], aspect 0.15; parallel rays along Y; side view.
- z_top: detector [2135, 308], aspect 0.14; parallel rays along Z; top view.
- x_rot30: detector [960, 1070], aspect 1.20; X rays, plus 30 deg about Y.
- x_rot60: detector [644, 1070], aspect 2.05; X rays, plus 60 deg about Y.
- Scale: multiplier 0.0840, so front-view foreground attenuation A99 = 3.000; orthogonal views carry the same multiplier and over-saturate (y_side A99 ~ 7.4, z_top ~ 13.1), so their color is edge-dominated.

## Results

| view | model | blur | sigma | blue fraction | mean Lab | mean RGB | dE(ref) |
|---|---|---|---|---|---|---|---|
| x_front | region | model | 0 | 0.555 | L* 46.5, a* -4.5, b* -15.7 | (70, 116, 136) | 3.9 |
| x_front | region | model | 0.5 | 0.544 | L* 46.5, a* -4.9, b* -15.3 | (70, 116, 136) | 3.3 |
| x_front | region | model | 1 | 0.517 | L* 46.4, a* -5.9, b* -14.1 | (69, 116, 133) | 2.0 |
| x_front | region | model | 2 | 0.483 | L* 46.4, a* -7.1, b* -13.2 | (67, 117, 132) | 1.0 |
| x_front | region | projection | 1 | 0.554 | L* 46.5, a* -4.6, b* -15.7 | (70, 116, 136) | 3.8 |
| x_front | region | projection | 2 | 0.551 | L* 46.5, a* -4.7, b* -15.6 | (70, 116, 136) | 3.7 |
| x_front | region | projection | 4 | 0.542 | L* 46.5, a* -5.0, b* -15.2 | (70, 116, 135) | 3.2 |
| y_side | region | model | 0 | 0.582 | L* 31.2, a* +2.0, b* -11.9 | (62, 77, 93) | 10.1 |
| y_side | region | model | 0.5 | 0.582 | L* 31.2, a* +1.6, b* -11.7 | (62, 77, 93) | 9.7 |
| y_side | region | model | 1 | 0.582 | L* 31.2, a* +0.2, b* -11.0 | (60, 78, 91) | 8.5 |
| y_side | region | model | 2 | 0.600 | L* 31.2, a* -1.1, b* -11.7 | (55, 79, 92) | 7.1 |
| y_side | region | projection | 1 | 0.582 | L* 31.2, a* +2.0, b* -11.9 | (62, 77, 93) | 10.0 |
| y_side | region | projection | 2 | 0.582 | L* 31.2, a* +1.9, b* -11.8 | (62, 77, 93) | 10.0 |
| y_side | region | projection | 4 | 0.581 | L* 31.2, a* +1.4, b* -11.5 | (62, 77, 92) | 9.6 |
| z_top | region | model | 0 | 0.572 | L* 36.7, a* +3.1, b* -13.7 | (73, 90, 109) | 11.0 |
| z_top | region | model | 0.5 | 0.577 | L* 36.7, a* +2.9, b* -13.7 | (72, 90, 110) | 10.7 |
| z_top | region | model | 1 | 0.583 | L* 36.7, a* +1.8, b* -13.5 | (70, 91, 109) | 9.7 |
| z_top | region | model | 2 | 0.590 | L* 36.8, a* +0.2, b* -13.9 | (64, 92, 109) | 8.1 |
| z_top | region | projection | 1 | 0.572 | L* 36.7, a* +3.1, b* -13.7 | (73, 90, 109) | 11.0 |
| z_top | region | projection | 2 | 0.573 | L* 36.7, a* +3.0, b* -13.7 | (73, 90, 109) | 10.9 |
| z_top | region | projection | 4 | 0.577 | L* 36.7, a* +2.8, b* -13.7 | (72, 91, 109) | 10.7 |
| x_rot30 | region | model | 0 | 0.579 | L* 46.0, a* -2.6, b* -17.2 | (70, 114, 137) | 6.3 |
| x_rot30 | region | model | 0.5 | 0.577 | L* 45.9, a* -3.0, b* -16.8 | (69, 114, 136) | 5.7 |
| x_rot30 | region | model | 1 | 0.572 | L* 45.9, a* -3.8, b* -16.1 | (68, 115, 135) | 4.7 |
| x_rot30 | region | model | 2 | 0.515 | L* 45.9, a* -6.0, b* -13.8 | (66, 116, 131) | 1.9 |
| x_rot30 | region | projection | 1 | 0.578 | L* 46.0, a* -2.7, b* -17.0 | (69, 114, 137) | 6.1 |
| x_rot30 | region | projection | 2 | 0.577 | L* 45.9, a* -3.1, b* -16.7 | (69, 114, 136) | 5.6 |
| x_rot30 | region | projection | 4 | 0.572 | L* 45.9, a* -3.7, b* -16.1 | (68, 115, 135) | 4.7 |
| x_rot60 | region | model | 0 | 0.564 | L* 42.0, a* -0.5, b* -14.3 | (71, 104, 122) | 7.4 |
| x_rot60 | region | model | 0.5 | 0.568 | L* 42.0, a* -0.6, b* -14.3 | (70, 104, 122) | 7.2 |
| x_rot60 | region | model | 1 | 0.570 | L* 42.0, a* -1.5, b* -13.7 | (69, 105, 121) | 6.4 |
| x_rot60 | region | model | 2 | 0.548 | L* 42.0, a* -4.4, b* -11.0 | (66, 106, 116) | 4.4 |
| x_rot60 | region | projection | 1 | 0.566 | L* 42.0, a* -0.5, b* -14.3 | (71, 104, 122) | 7.4 |
| x_rot60 | region | projection | 2 | 0.568 | L* 42.0, a* -0.7, b* -14.2 | (70, 104, 122) | 7.2 |
| x_rot60 | region | projection | 4 | 0.568 | L* 42.0, a* -1.5, b* -13.6 | (69, 105, 121) | 6.3 |
| x_front | knife | projection | 0 | 0.473 | L* 46.3, a* +3.2, b* -8.7 | (97, 112, 124) | 12.2 |
| x_front | knife | projection | 1 | 0.473 | L* 46.3, a* +3.2, b* -8.7 | (97, 112, 124) | 12.2 |
| x_front | knife | projection | 2 | 0.473 | L* 46.3, a* +3.1, b* -8.6 | (97, 111, 124) | 12.2 |
| x_front | knife | projection | 4 | 0.475 | L* 46.3, a* +2.9, b* -8.6 | (96, 111, 124) | 12.0 |

