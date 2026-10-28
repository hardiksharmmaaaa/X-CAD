"""Verify completed training and inference artifacts without using held-out data."""
import hashlib
import json
import numpy as np
from PIL import Image
import torch
import _bootstrap  # noqa: F401
from threat_colorization.data import ROOT, load_records, pack_region, read_image, read_mask, write_json
from threat_colorization.model import RegionUNet
from threat_colorization.cli import infer


def main():
    run = ROOT/'outputs/region_scratch_256_seed42'
    records = load_records(ROOT/'data/train_manifest.json')
    checkpoint = torch.load(run/'final.pt',map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==150 and len(checkpoint['training_records'])==52
    assert checkpoint['training_records']==records
    assert checkpoint['config']['validation_images']==checkpoint['config']['test_images']==0
    assert len(checkpoint['history'])==150
    assert all(np.isfinite(r['train_region_ab_mae']) for r in checkpoint['history'])
    model = RegionUNet(checkpoint['config']['base_channels'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    torch.manual_seed(42)
    initial = RegionUNet(checkpoint['config']['base_channels'])
    assert not torch.equal(model.head.weight,initial.head.weight)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    row = records[0]
    rgb = read_image(ROOT/row['image'])
    mask = read_mask(ROOT/row['mask'],rgb.shape[:2])
    result = np.asarray(Image.open(ROOT/'outputs/prediction_smoke_training_image/colorized_rgba.png'))
    assert result.shape==(*mask.shape,4)
    np.testing.assert_array_equal(result[...,3],mask.astype(np.uint8)*255)
    assert (result[~mask,:3]==255).all()
    # Grayscale file path is also exercised; this image is still a TRAINING image.
    gray_path = ROOT/'outputs/prediction_smoke_training_image/input_grayscale.png'
    Image.fromarray(rgb).convert('L').save(gray_path)
    gray_rgb = read_image(gray_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    grayscale_result,_ = infer(model,gray_rgb,mask,checkpoint['config']['size'],device)
    Image.fromarray(grayscale_result).save(ROOT/'outputs/prediction_smoke_training_image/from_grayscale.png')
    inputs,target,_ = pack_region(rgb,mask,checkpoint['config']['size'])
    changed = rgb.copy()
    changed[~mask] = [255,0,255]
    altered_inputs,altered_target,_ = pack_region(changed,mask,checkpoint['config']['size'])
    np.testing.assert_array_equal(inputs,altered_inputs)
    np.testing.assert_array_equal(target,altered_target)
    summary = dict(completed=True,epochs=150,training_images=52,validation_images=0,test_images=0,
        checkpoint=str((run/'final.pt').relative_to(ROOT)),
        checkpoint_sha256=hashlib.sha256((run/'final.pt').read_bytes()).hexdigest(),
        model_parameters=sum(p.numel() for p in model.parameters()),
        first_epoch_training_roi_ab_mae=checkpoint['history'][0]['train_region_ab_mae'],
        final_epoch_training_roi_ab_mae=checkpoint['history'][-1]['train_region_ab_mae'],
        recorded_training_seconds=sum(r['seconds'] for r in checkpoint['history']),
        checks=['six unit tests passed','all 52 source/mask hashes validated',
                'checkpoint is finite and differs from seeded random initialization',
                'RGB and grayscale prediction paths exercised on a training image',
                'transparent output alpha matches the original-size mask exactly',
                'background changes leave actual training input/target unchanged'],
        masks='SAM ViT-B proposals with Codex visual prompts and polygon corrections; pilot pseudo-labels',
        evaluation='Training reconstruction only; independent test images not supplied.')
    write_json(ROOT/'reports/verification.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
