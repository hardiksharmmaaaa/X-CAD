"""Integrity checks for the STCray rerun; synthetic fixtures are not model evidence."""
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from stcray_experiment import (object_group, verify_isolation, PackedDataset,
                               per_image_error, cleaned_ct_mask, fit_baselines)
from stcray_experiment import replace_with_retry


class IntegrityTests(unittest.TestCase):
    def test_transient_windows_file_lock_is_retried(self):
        temporary=Mock();temporary.replace.side_effect=[PermissionError('locked'),None]
        with patch('stcray_experiment.time.sleep'):
            replace_with_retry(temporary,'destination')
        self.assertEqual(temporary.replace.call_count,2)

    def test_permanent_file_lock_fails_visibly(self):
        temporary=Mock();temporary.replace.side_effect=PermissionError('locked')
        with patch('stcray_experiment.time.sleep'),self.assertRaises(PermissionError):
            replace_with_retry(temporary,'destination')
    def test_bag_variants_are_same_object(self):
        self.assertEqual(object_group('sequence:battery5_b2'),object_group('sequence:battery5_b7'))
        self.assertNotEqual(object_group('sequence:battery5_b2'),object_group('sequence:battery9_b2'))

    def test_cross_split_duplicate_rejected(self):
        r=[dict(group_id=s,sha256=str(i),split=s) for i,s in enumerate(('train','val','test'))]
        verify_isolation(r)
        r[1]['sha256']=r[0]['sha256']
        with self.assertRaises(ValueError):verify_isolation(r)
        r[1]['sha256']='1';r[1]['group_id']=r[0]['group_id']
        with self.assertRaises(ValueError):verify_isolation(r)

    def test_reference_chroma_cannot_enter_input(self):
        a=np.zeros((2,4,32,32),np.float16);a[:,1]=1;a[1,2:]=.7
        ds=PackedDataset(a,[0,1])
        x0,y0=ds[0];x1,y1=ds[1]
        self.assertTrue(torch.equal(x0,x1));self.assertFalse(torch.equal(y0,y1))

    def test_seeded_augmentation_is_initialization_independent(self):
        a=np.arange(4*32*32,dtype=np.float32).reshape(1,4,32,32)
        d0=PackedDataset(a,[0],True,42);d1=PackedDataset(a,[0],True,42)
        d0.epoch=d1.epoch=4
        self.assertTrue(torch.equal(d0[0][0],d1[0][0]))

    def test_padding_not_scored(self):
        p=torch.ones(1,2,4,4);y=torch.zeros_like(p);m=torch.zeros(1,1,4,4)
        m[:,:,1:3,1:3]=1;p[:,:,1:3,1:3]=0
        self.assertEqual(per_image_error(p,y,m).item(),0)

    def test_annotation_excluded(self):
        rgb=np.zeros((100,100,3),np.uint8);rgb[30:70,30:70]=160;rgb[3:5,3:8]=255
        mask=cleaned_ct_mask(rgb)
        self.assertTrue(mask[50,50]);self.assertFalse(mask[3,4])

    def test_baseline_uses_only_training_indices(self):
        a=np.zeros((2,4,32,32),np.float16);a[:,1]=1;a[0,2:]=.25;a[1,2:]=.75
        tables=fit_baselines(a,[0])
        np.testing.assert_allclose(tables['constant_train_ab_mae'],.25)


if __name__=='__main__':unittest.main()
