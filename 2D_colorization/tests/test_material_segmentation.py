"""Checks of learning code and data rules, using disposable artificial images.

These tests validate implementation only, not material recognition accuracy.
Run with the documented PyTorch environment, not the default project Python.
"""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    raise unittest.SkipTest('Material tests require the PyTorch environment described in README.md.')

from colorization.materials import CLASSES, build_model, letterbox, restore_logits, validate_manifest, metrics_from_confusion, main


class MaterialSegmentationChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_manifest(self, same_group=False, only_metal=False):
        data = self.root / 'data'
        data.mkdir(exist_ok=True)
        rows = []
        for index, split in enumerate(('train', 'val')):
            pixels = np.random.default_rng(index).integers(20, 220, (24, 40, 3), dtype=np.uint8)
            mask = np.zeros((24, 40), dtype=np.uint8)
            mask[3:21, 5:18] = 1
            mask[3:21, 21:35] = 1 if only_metal else 2
            mask[:2, :] = 255
            Image.fromarray(pixels).save(data / ('image%d.png' % index))
            Image.fromarray(mask).save(data / ('mask%d.png' % index))
            rows.append({'image': 'data/image%d.png' % index, 'mask': 'data/mask%d.png' % index,
                         'group_id': 'same' if same_group else 'object%d' % index, 'split': split})
        path = self.root / 'manifest.csv'
        self.write_rows(path, rows)
        return path, rows

    @staticmethod
    def write_rows(path, rows):
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['image', 'mask', 'group_id', 'split'])
            writer.writeheader()
            writer.writerows(rows)

    def test_network_learns_by_updating_weights(self):
        torch.manual_seed(2)
        model = build_model(base_channels=4)
        model.train()
        source = torch.rand(2, 3, 32, 48)
        target = torch.zeros(2, 32, 48, dtype=torch.long)
        target[:, 8:24, 5:20] = 1
        target[:, 8:24, 24:40] = 2
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        before = next(model.parameters()).detach().clone()
        losses = []
        for _ in range(8):
            optimizer.zero_grad()
            logits = model(source)
            self.assertEqual(tuple(logits.shape), (2, 4, 32, 48))
            loss = torch.nn.functional.cross_entropy(logits, target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        self.assertFalse(torch.equal(before, next(model.parameters())))
        self.assertLess(losses[-1], losses[0])

    def test_letterboxing_preserves_class_ids_and_restores_dimensions(self):
        pixels = np.full((20, 40, 3), 100, dtype=np.uint8)
        mask = np.zeros((20, 40), dtype=np.uint8)
        mask[:, 10:20] = 1
        mask[:, 20:30] = 2
        image, labels, geometry = letterbox(pixels, 32, mask)
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertTrue(set(np.unique(labels)).issubset({0, 1, 2, 255}))
        self.assertTrue(np.any(labels == 255))
        logits = torch.zeros(4, 32, 32)
        logits[1] = 5.0
        restored = restore_logits(logits, geometry)
        self.assertEqual(tuple(restored.shape), (4, 20, 40))
        self.assertTrue(torch.all(restored.argmax(0) == 1))

    def test_material_masks_are_required_and_invalid_labels_are_rejected(self):
        manifest, _ = self.make_manifest()
        report = validate_manifest(manifest, require_training=True)
        self.assertEqual(len(report['records']), 2)
        bad_mask = np.zeros((24, 40), dtype=np.uint8)
        bad_mask[2, 2] = 7
        Image.fromarray(bad_mask).save(self.root / 'data/mask0.png')
        with self.assertRaises(ValueError):
            validate_manifest(manifest, require_training=True)
        Image.fromarray(np.full((24, 40), 255, dtype=np.uint8)).save(self.root / 'data/mask0.png')
        with self.assertRaises(ValueError):
            validate_manifest(manifest, require_training=True)

    def test_same_object_cannot_cross_train_validation(self):
        manifest, _ = self.make_manifest(same_group=True)
        with self.assertRaises(ValueError):
            validate_manifest(manifest, require_training=True)

    def test_all_metal_examples_cannot_train_metal_plastic_task(self):
        manifest, _ = self.make_manifest(only_metal=True)
        with self.assertRaises(ValueError):
            validate_manifest(manifest, require_training=True)

    def test_validation_must_cover_the_materials_being_evaluated(self):
        manifest, _ = self.make_manifest()
        Image.fromarray(np.zeros((24, 40), dtype=np.uint8)).save(self.root / 'data/mask1.png')
        with self.assertRaises(ValueError):
            validate_manifest(manifest, require_training=True)

    def test_metrics_exclude_absent_classes_and_measure_region_errors(self):
        perfect = metrics_from_confusion(np.diag([100, 20, 30, 0]))
        self.assertAlmostEqual(perfect['foreground_miou'], 1.0)
        self.assertIsNone(perfect['per_class_iou']['other_inorganic'])
        wrong = np.diag([100, 20, 30, 0])
        wrong[1, 2] = 10
        scores = metrics_from_confusion(wrong)
        self.assertAlmostEqual(scores['per_class_iou']['metal'], 20.0 / 30.0)
        self.assertAlmostEqual(scores['per_class_iou']['plastic_or_other_organic'], 30.0 / 40.0)

    def test_palette_uses_predicted_class_and_untrained_classes_abstain(self):
        source = np.full((24, 40, 3), 128, dtype=np.uint8)
        image_path = self.root / 'source.png'
        Image.fromarray(source).save(image_path)
        for class_id, expected_color in ((1, [45, 70, 175]), (2, [235, 135, 35]), (3, None)):
            model = build_model(base_channels=4)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.head.bias[class_id] = 10
            checkpoint = self.root / ('constant%d.pt' % class_id)
            config = {'format_version': 1, 'architecture': 'compact_unet_from_scratch',
                      'classes': CLASSES, 'base_channels': 4, 'size': 32,
                      'trained_class_ids': [0, 1, 2]}
            torch.save({'config': config, 'state_dict': model.state_dict()}, checkpoint)
            output = self.root / ('colors%d' % class_id)
            self.assertEqual(main(['predict', '--checkpoint', str(checkpoint), '--input', str(image_path),
                                   '--output', str(output), '--device', 'cpu']), 0)
            labels = np.array(Image.open(output / 'source.png_classes.png'))
            color = np.array(Image.open(output / 'source.png_color.png'))
            if expected_color is None:
                self.assertTrue(np.all(labels == 255))
                np.testing.assert_array_equal(color, source)
            else:
                self.assertTrue(np.all(labels == class_id))
                pixel = np.rint(np.array(expected_color) * (0.25 + 0.75 * 128 / 255)).astype(np.uint8)
                np.testing.assert_array_equal(color, np.broadcast_to(pixel, color.shape))
            with np.load(output / 'source.png_confidence.npz') as saved:
                scores = saved['confidence']
                self.assertEqual(scores.shape, source.shape[:2])
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(np.all((scores >= 0) & (scores <= 1)))

    def test_train_checkpoint_and_predict_roundtrip(self):
        manifest, _ = self.make_manifest()
        model_dir = self.root / 'training'
        result = main(['train', '--manifest', str(manifest), '--output', str(model_dir),
                       '--epochs', '2', '--size', '32', '--batch-size', '1',
                       '--base-channels', '4', '--device', 'cpu'])
        self.assertIn(result, (0, None))
        checkpoint = model_dir / 'best.pt'
        self.assertTrue(checkpoint.is_file())
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.assertIsInstance(saved, dict)
        prediction = self.root / 'prediction'
        result = main(['predict', '--checkpoint', str(checkpoint),
                       '--input', str(self.root / 'data/image0.png'), '--output', str(prediction),
                       '--device', 'cpu', '--confidence-threshold', '0.99'])
        self.assertIn(result, (0, None))
        pngs = list(prediction.rglob('*.png'))
        self.assertGreaterEqual(len(pngs), 2)
        for path in pngs:
            with Image.open(path) as image:
                self.assertEqual(image.size, (40, 24))
        self.assertTrue((prediction / 'manifest.json').is_file())
        # No overwrite of an existing trained model or prediction set.
        sentinel = (prediction / 'manifest.json').read_bytes()
        result = main(['predict', '--checkpoint', str(checkpoint),
                       '--input', str(self.root / 'data/image0.png'), '--output', str(prediction),
                       '--device', 'cpu'])
        self.assertNotEqual(result, 0)
        self.assertEqual((prediction / 'manifest.json').read_bytes(), sentinel)


if __name__ == '__main__':
    unittest.main()
