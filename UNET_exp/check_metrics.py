import json

with open(r'D:\2D_Colorization\X-CAD\UNET_exp\runs\stcray_v1\report\metrics.json') as f:
    m = json.load(f)

print('=== pocket_knife ===')
for k, v in m['pocket_knife'].items():
    if 'ab_mae' in v:
        print(f'  {k}: ab_mae={v["ab_mae"]:.5f}, grayscale={v["grayscale_ab_mae"]:.5f}, nonwhite={v["nonwhite_ab_mae"]:.5f}')

print('=== wrench ===')
for k, v in m['wrench'].items():
    if 'ab_mae' in v:
        print(f'  {k}: ab_mae={v["ab_mae"]:.5f}, grayscale={v["grayscale_ab_mae"]:.5f}, nonwhite={v["nonwhite_ab_mae"]:.5f}')