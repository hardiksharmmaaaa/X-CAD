"""Synthetic checks verify software, not scanner/CT color accuracy."""
import csv
import json
import shutil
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
    raise unittest.SkipTest('Learned color tests require PyTorch.')

from colorization.cli import main as cli
from colorization.color_data import (FIELDS, audit_records, lab_to_rgb, load_manifest,
                                     pack_image, read_image, rgb_to_lab)
from colorization.learned_colors import ColorUNet, load_checkpoint, masked_l1


class LearnedColorsChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def image(self, path, seed=0):
        path.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.random.default_rng(seed).integers(20, 220, (23, 41, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(path)
        return rgb

    def manifest(self):
        rows = []
        for dataset in ('stcray', 'pidray'):
            for split in ('train', 'val', 'test'):
                index = len(rows)
                path = self.root / 'data' / f'{dataset}_{split}.png'
                self.image(path, index)
                rows.append(dict(image=str(path), dataset=dataset, group_id=f'group{index}', split=split, sha256=''))
        manifest = self.root / 'manifest.csv'
        with manifest.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return manifest, rows

    def test_lab_reference_and_round_trip(self):
        rgb = np.array([[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
        lab = rgb_to_lab(rgb)
        np.testing.assert_allclose(lab[0, 0], [0, 0, 0], atol=1e-3)
        np.testing.assert_allclose(lab[0, 1], [100, 0, 0], atol=1e-3)
        np.testing.assert_allclose(lab[0, 2], [53.2408, 80.0925, 67.2032], atol=0.002)
        random_rgb = np.random.default_rng(7).integers(0, 256, (31, 27, 3), dtype=np.uint8)
        np.testing.assert_allclose(lab_to_rgb(rgb_to_lab(random_rgb)) * 255, random_rgb, atol=0.01)

    def test_padding_never_affects_loss(self):
        light, chroma, valid, (top, left, h, w) = pack_image(np.full((12, 40, 3), [40, 90, 160], np.uint8), 32)
        self.assertEqual(light.shape, (1, 32, 32))
        self.assertEqual(int(valid.sum()), h * w)
        target = torch.from_numpy(chroma)[None]
        validity = torch.from_numpy(valid)[None]
        predicted = target + 100 * (1 - validity)
        self.assertEqual(masked_l1(predicted, target, validity).item(), 0)
        self.assertAlmostEqual(masked_l1(predicted + validity * 0.2, target, validity).item(), 0.2, places=5)

    def test_grayscale_target_stack_and_16_bit_are_rejected(self):
        path = self.root / 'gray.png'
        Image.fromarray(np.full((16, 16), 100, np.uint8)).save(path)
        self.assertEqual(read_image(path).shape, (16, 16, 3))
        with self.assertRaisesRegex(ValueError, 'grayscale target'):
            read_image(path, color_target=True)
        deep = self.root / 'deep.tif'
        Image.fromarray(np.full((16, 16), 1000, np.uint16)).save(deep)
        with self.assertRaisesRegex(ValueError, '8-bit'):
            read_image(deep)
        stack = self.root / 'stack.tif'
        first = Image.new('RGB', (16, 16), (10, 80, 90))
        first.save(stack, save_all=True, append_images=[first])
        with self.assertRaisesRegex(ValueError, 'single'):
            read_image(stack)

    def test_group_content_and_duplicate_guards(self):
        path, rows = self.manifest()
        audit = load_manifest(path)
        self.assertEqual(audit['styles'], ['pidray', 'stcray'])
        rows[1]['group_id'] = rows[0]['group_id']
        with self.assertRaisesRegex(ValueError, 'Group leakage'):
            audit_records(rows)
        rows[1]['group_id'] = 'separate'
        Image.open(rows[0]['image']).save(rows[1]['image'])
        rows[1]['sha256'] = ''
        with self.assertRaisesRegex(ValueError, 'Duplicate decoded'):
            audit_records(rows)
        self.image(Path(rows[0]['image']), 999)
        with self.assertRaisesRegex(ValueError, 'changed'):
            audit_records(audit['records'])

    def test_network_learns_and_uses_style(self):
        torch.manual_seed(3)
        model = ColorUNet(2, base_channels=2)
        light = torch.zeros(2, 1, 32, 48)
        styles = torch.tensor([0, 1])
        targets = torch.zeros(2, 2, 32, 48)
        targets[0] = 0.3
        targets[1] = -0.3
        valid = torch.ones(2, 1, 32, 48)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = masked_l1(model(light, styles), targets, valid).item()
        for _ in range(100):
            optimizer.zero_grad()
            loss = masked_l1(model(light, styles), targets, valid)
            loss.backward()
            optimizer.step()
        result = model(light, styles)
        self.assertEqual(tuple(result.shape), (2, 2, 32, 48))
        self.assertLess(masked_l1(result, targets, valid).item(), initial * 0.6)
        self.assertGreater(result[0].mean().item(), result[1].mean().item() + 0.2)

    def test_prepare_preserves_test_and_groups(self):
        train_dir, test_dir = self.root / 'original_train', self.root / 'official_test'
        mapping = []
        for i in range(6):
            directory = train_dir if i < 4 else test_dir
            self.image(directory / f'{i}.png', i)
            mapping.append({'dataset': 'stcray', 'image': f'{i}.png', 'group_id': f'g{i // 2}'})
        groups = self.root / 'groups.csv'
        with groups.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['dataset', 'image', 'group_id'])
            writer.writeheader()
            writer.writerows(mapping)
        manifest = self.root / 'index.csv'
        self.assertEqual(cli(['prepare-colors', '--source', 'stcray', 'train', str(train_dir),
                              '--source', 'stcray', 'test', str(test_dir), '--groups', str(groups),
                              '--output', str(manifest)]), 0)
        audit = load_manifest(manifest)
        self.assertEqual(audit['counts']['stcray'], {'train': 2, 'val': 2, 'test': 2})
        self.assertTrue(all(r['split'] == 'test' for r in audit['records'] if Path(r['image']).parent == test_dir))

    def test_full_workflow_resume_prediction_evaluation(self):
        manifest, rows = self.manifest()
        output = self.root / 'training'
        base = ['train-colors', '--manifest', str(manifest), '--output', str(output), '--device', 'cpu']
        self.assertEqual(cli(base + ['--epochs', '1', '--size', '32', '--base-channels', '2', '--batch-size', '2']), 0)
        _, before = load_checkpoint(output / 'last.pt')
        self.assertEqual(before['epoch'], 1)
        self.assertEqual(cli(base + ['--resume', str(output / 'last.pt'), '--epochs', '2']), 0)
        _, after = load_checkpoint(output / 'last.pt')
        self.assertEqual(after['epoch'], 2)
        self.assertEqual(after['config']['size'], 32)
        self.assertEqual(len(after['history']), 2)
        self.assertTrue(any(not torch.equal(before['state_dict'][k], after['state_dict'][k]) for k in before['state_dict']))
        prediction = self.root / 'prediction'
        args = ['predict-colors', '--checkpoint', str(output / 'best.pt'), '--input', rows[2]['image'],
                '--style', 'stcray', '--output', str(prediction), '--device', 'cpu']
        self.assertEqual(cli(args), 0)
        manifest_out = json.loads((prediction / 'manifest.json').read_text())
        self.assertTrue(manifest_out['completed'])
        with Image.open(prediction / manifest_out['images'][0]['output']) as image:
            self.assertEqual(image.size, (41, 23))
            self.assertEqual(image.mode, 'RGB')
        self.assertEqual(cli(args), 2)  # Never silently overwrite generated artifacts.
        evaluation = self.root / 'evaluation'
        self.assertEqual(cli(['evaluate-colors', '--checkpoint', str(output / 'best.pt'), '--manifest', str(manifest),
                              '--output', str(evaluation), '--device', 'cpu']), 0)
        metrics = json.loads((evaluation / 'metrics.json').read_text())
        self.assertEqual(set(metrics['per_dataset']), {'stcray', 'pidray'})
        self.assertEqual(len(metrics['examples']), 2)
        self.assertTrue(np.isfinite(metrics['macro_ab_mae']))
        # A separate CSV cannot relabel a training reference as an unseen test.
        leak_manifest = self.root / 'leak.csv'
        with leak_manifest.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerow(dict(rows[0], split='test', group_id='renamed'))
        leak_output = self.root / 'leak_evaluation'
        self.assertEqual(cli(['evaluate-colors', '--checkpoint', str(output / 'best.pt'),
                              '--manifest', str(leak_manifest), '--output', str(leak_output), '--device', 'cpu']), 2)
        self.assertFalse(leak_output.exists())
        args[args.index('--style') + 1] = 'unknown'
        args[args.index('--output') + 1] = str(self.root / 'bad_prediction')
        self.assertEqual(cli(args), 2)
        self.assertFalse((self.root / 'bad_prediction').exists())
        self.image(Path(rows[0]['image']), 1234)
        self.assertEqual(cli(base + ['--resume', str(output / 'last.pt'), '--epochs', '3']), 2)

    def test_resume_matches_uninterrupted_training(self):
        manifest, _ = self.manifest()
        def run(directory, epochs, resume=False):
            argv = ['train-colors', '--manifest', str(manifest), '--output', str(directory),
                    '--epochs', str(epochs), '--size', '32', '--base-channels', '2',
                    '--batch-size', '2', '--augment', '--device', 'cpu']
            if resume:
                argv += ['--resume', str(directory / 'last.pt')]
            self.assertEqual(cli(argv), 0)
        continuous, resumed = self.root / 'continuous', self.root / 'resumed'
        run(continuous, 2)
        run(resumed, 1)
        run(resumed, 2, resume=True)
        _, a = load_checkpoint(continuous / 'last.pt')
        _, b = load_checkpoint(resumed / 'last.pt')
        for key in a['state_dict']:
            self.assertTrue(torch.equal(a['state_dict'][key], b['state_dict'][key]), key)

    def test_resume_after_dataset_relocation_preserves_split_guards(self):
        manifest, rows = self.manifest()
        output = self.root / 'training'
        base = ['train-colors', '--manifest', str(manifest), '--output', str(output),
                '--size', '32', '--base-channels', '2', '--batch-size', '2', '--device', 'cpu']
        self.assertEqual(cli(base + ['--epochs', '1']), 0)
        shutil.move(str(self.root / 'data'), str(self.root / 'moved_data'))
        for row in rows:
            row['image'] = str(self.root / 'moved_data' / Path(row['image']).name)

        def save_rows():
            with manifest.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

        save_rows()
        resume = base + ['--resume', str(output / 'last.pt')]
        self.assertEqual(cli(resume + ['--epochs', '2']), 0)
        rows[0]['group_id'] = 'changed_after_training'
        save_rows()
        self.assertEqual(cli(resume + ['--epochs', '3']), 2)
        _, checkpoint = load_checkpoint(output / 'last.pt')
        self.assertEqual(checkpoint['epoch'], 2)

    def test_foreign_checkpoint_rejected(self):
        path = self.root / 'foreign.pt'
        torch.save({'config': {'architecture': 'compact_unet_from_scratch'}, 'state_dict': {}}, path)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            load_checkpoint(path)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_mixed_precision_training_and_resume(self):
        manifest, _ = self.manifest()
        output = self.root / 'cuda_training'
        args = ['train-colors', '--manifest', str(manifest), '--output', str(output),
                '--epochs', '1', '--size', '32', '--base-channels', '2', '--batch-size', '2',
                '--amp', '--device', 'cuda']
        self.assertEqual(cli(args), 0)
        args[args.index('--epochs') + 1] = '2'
        self.assertEqual(cli(args + ['--resume', str(output / 'last.pt')]), 0)
        status = json.loads((output / 'run_status.json').read_text())
        self.assertTrue(status['amp_active'])
        self.assertTrue(status['completed'])


if __name__ == '__main__':
    unittest.main()
