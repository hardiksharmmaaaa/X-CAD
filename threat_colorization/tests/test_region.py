import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from threat_colorization.data import pack_region, read_mask, rgb_to_lab
from threat_colorization.model import RegionUNet, region_l1


class RegionTests(unittest.TestCase):
    def sample(self):
        rgb = np.full((60,100,3),[225,40,75],dtype=np.uint8)
        mask = np.zeros((60,100),bool)
        mask[15:45,25:75] = True
        mask[24:35,40:60] = False  # Handle hole must remain excluded.
        return rgb,mask

    def test_outside_pixels_never_affect_input_or_target(self):
        rgb,mask = self.sample()
        a,b,meta = pack_region(rgb,mask,64)
        other = rgb.copy()
        other[~mask] = [0,255,0]
        c,d,_ = pack_region(other,mask,64)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        self.assertEqual(meta['box'],[25,15,75,45])
        self.assertTrue((a[0][a[1]==0]==1).all())
        self.assertTrue((b[:,a[1]==0]==0).all())

    def test_masked_loss_has_no_background_gradient(self):
        prediction = torch.zeros((2,2,4,4),requires_grad=True)
        target = torch.ones_like(prediction)
        mask = torch.zeros((2,1,4,4))
        mask[0,:,1,1] = 1
        mask[1,:,1:3,1:3] = 1
        loss = region_l1(prediction,target,mask)
        self.assertAlmostEqual(loss.item(),1)
        loss.backward()
        self.assertTrue(torch.all(prediction.grad[mask.expand_as(prediction)==0]==0))
        self.assertAlmostEqual(prediction.grad[0].abs().sum().item(),.5)
        self.assertAlmostEqual(prediction.grad[1].abs().sum().item(),.5)

    def test_empty_and_full_masks_rejected(self):
        rgb,mask = self.sample()
        for bad in (np.zeros_like(mask),np.ones_like(mask)):
            with self.assertRaises(ValueError):
                pack_region(rgb,bad,64)
        with self.assertRaises(ValueError):
            region_l1(torch.zeros(1,2,4,4),torch.zeros(1,2,4,4),torch.zeros(1,1,4,4))

    def test_unet_optimization_and_checkpoint_roundtrip(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        model = RegionUNet(2)
        rgb,mask = self.sample()
        inputs,target,_ = pack_region(rgb,mask,32)
        x,y = torch.from_numpy(inputs)[None],torch.from_numpy(target)[None]
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        before = model.head.weight.detach().clone()
        loss = region_l1(model(x),y,x[:,1:2])
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(before,model.head.weight))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'weights.pt'
            torch.save(model.state_dict(),path)
            fresh = RegionUNet(2)
            fresh.load_state_dict(torch.load(path,weights_only=True))
            torch.testing.assert_close(model(x),fresh(x))

    def test_original_size_binary_mask_required(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'mask.png'
            Image.fromarray(np.full((10,10),128,np.uint8)).save(path)
            with self.assertRaises(ValueError):
                read_mask(path,(10,10))
            rgb,mask = self.sample()
            Image.fromarray(mask.astype(np.uint8)*255).save(path)
            np.testing.assert_array_equal(read_mask(path,mask.shape),mask)
            with self.assertRaises(ValueError):
                read_mask(path,(20,20))

    def test_prediction_input_does_not_include_target_chroma(self):
        rgb,mask = self.sample()
        x,y,_ = pack_region(rgb,mask,64)
        self.assertEqual(x.shape,(2,64,64))
        self.assertEqual(y.shape,(2,64,64))
        self.assertTrue(set(np.unique(x[1])).issubset({0.,1.}))


if __name__=='__main__':
    unittest.main()
