"""Real model integration plus geometry, preservation and validation checks."""
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
import zipfile

import numpy as np
from PIL import Image

from backend.imaging import candidate_mask, composite, decode


def encoded(rgb, fmt='PNG'):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format=fmt)
    return stream.getvalue()


class ImagingTests(unittest.TestCase):
    def setUp(self):
        self.bag = np.random.default_rng(4).integers(40, 240, (80, 100, 3), dtype=np.uint8)
        self.threat = np.full((20, 30, 3), [40, 100, 170], np.uint8)
        self.mask = np.full((20, 30), 255, np.uint8)
        self.transform = dict(x=50, y=40, scale=1, rotation=0)

    def test_overlay_identity_rgb_and_outside_preservation(self):
        result, mask = composite(self.bag, self.threat, self.mask, self.transform, 'overlay', 1, 0)
        np.testing.assert_array_equal(result[30:50, 35:65], self.threat)
        np.testing.assert_array_equal(result[mask == 0], self.bag[mask == 0])

    def test_zero_strength_exact_identity(self):
        result, _ = composite(self.bag, self.threat, self.mask, self.transform, 'xray', 0, 1)
        np.testing.assert_array_equal(result, self.bag)

    def test_rotation_mask_and_color_stay_aligned(self):
        p = dict(self.transform, rotation=90)
        result, mask = composite(self.bag, self.threat, self.mask, p, 'overlay', 1, 0)
        ys, xs = np.nonzero(mask)
        self.assertEqual((xs.max() - xs.min() + 1, ys.max() - ys.min() + 1), (20, 30))
        np.testing.assert_array_equal(result[mask == 0], self.bag[mask == 0])
        np.testing.assert_array_equal(result[mask == 255], np.tile([40, 100, 170], (int((mask == 255).sum()), 1)))

    def test_outside_and_empty_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'beyond'):
            composite(self.bag, self.threat, self.mask, dict(self.transform, x=2), 'xray', 1, 1)
        with self.assertRaisesRegex(ValueError, 'empty'):
            composite(self.bag, self.threat, self.mask * 0, self.transform, 'xray', 1, 1)

    def test_alpha_and_orientation(self):
        rgba = np.full((12, 20, 4), [90, 50, 20, 255], np.uint8)
        rgba[:, :5, 3] = 0
        rgb, alpha = decode(encoded(rgba))
        self.assertEqual(alpha.shape, (12, 20))
        self.assertTrue(np.all(rgb[:, :5] == 255))
        im = Image.fromarray(rgba[..., :3]); exif = im.getexif(); exif[274] = 6
        stream = io.BytesIO(); im.save(stream, format='JPEG', exif=exif)
        normalized, _ = decode(stream.getvalue())
        self.assertEqual(normalized.shape, (20, 12, 3))

    def test_border_mask_keeps_thin_structures(self):
        rgb = np.full((30, 30, 3), 255, np.uint8)
        rgb[5:25, 14] = 0
        mask = candidate_mask(rgb)
        self.assertTrue(np.all(mask[5:25, 14] == 255))
        self.assertEqual(mask[0, 0], 0)

    def test_corrupt_and_deep_inputs_rejected(self):
        with self.assertRaises(ValueError):
            decode(b'not an image')
        with self.assertRaises(ValueError):
            decode(encoded(np.full((20, 20), 1000, np.uint16)))


class FullWorkflowTests(unittest.TestCase):
    def test_real_checkpoint_upload_mask_render_export(self):
        from fastapi.testclient import TestClient
        from backend import store
        from backend.main import app
        previous = store.STORAGE
        with tempfile.TemporaryDirectory(prefix='studio-test-') as folder:
            os.environ['BAGGAGE_STORAGE'] = folder
            store.STORAGE = Path(folder)
            try:
                with TestClient(app) as client:
                    rgba = np.full((80, 120, 4), 255, np.uint8)
                    rgba[..., 3] = 0
                    rgba[25:55, 15:105] = [85, 85, 85, 255]
                    upload = client.post('/api/assets', data={'role': 'threat'}, files={'file': ('threat.png', encoded(rgba), 'image/png')})
                    self.assertEqual(upload.status_code, 200, upload.text)
                    threat = upload.json()
                    baggage_rgb = np.random.default_rng(9).integers(100, 250, (200, 300, 3), dtype=np.uint8)
                    bag = client.post('/api/assets', data={'role': 'baggage'}, files={'file': ('bag.jpg', encoded(baggage_rgb, 'JPEG'), 'image/jpeg')}).json()
                    def wait(response):
                        self.assertEqual(response.status_code, 202, response.text)
                        job = response.json(); started = time.monotonic()
                        while job['state'] in ('queued', 'running'):
                            self.assertLess(time.monotonic() - started, 120, 'Worker timeout')
                            time.sleep(.2)
                            job = client.get('/api/jobs/' + job['id']).json()
                        self.assertEqual(job['state'], 'succeeded', job)
                        return job['result']
                    color_request = {'asset_id': threat['id'], 'mask_id': threat['mask']['id']}
                    color = wait(client.post('/api/colorizations', json=color_request))
                    # Compare adapter output against the actual shared helper, not a mock.
                    from backend.worker import colorize
                    normalized = np.asarray(Image.open(store.directory(threat['id']) / 'normalized.png'))
                    source_mask = np.asarray(Image.open(store.directory(threat['mask']['id']) / 'mask.png'))
                    direct = colorize(normalized, source_mask)
                    actual = np.asarray(Image.open(store.directory(color['id']) / 'image.png'))
                    np.testing.assert_array_equal(actual, direct)
                    from backend import worker
                    helpers = worker.region_helpers()
                    expected, _ = helpers.infer(worker._model, normalized, source_mask >= 128,
                                                 worker._config['size'], worker._device)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(color['model_format'], 'region_lab_unet_v1')
                    self.assertEqual(color['training_images'], 52)
                    self.assertEqual(client.get('/api/health').json()['model_id'], 'region_knife_52_epoch150')
                    rgba_download = client.get(f"/api/assets/{color['id']}/rgba.png")
                    rgba_result = np.asarray(Image.open(io.BytesIO(rgba_download.content)))
                    np.testing.assert_array_equal(rgba_result[..., 3], source_mask)
                    self.assertTrue((actual[source_mask == 0] == 255).all())
                    body = dict(color_id=color['id'], baggage_id=bag['id'], mask_id=threat['mask']['id'],
                                transform=dict(x=150, y=100, scale=1, rotation=24), mode='xray', strength=.8, softness=1, revision=5)
                    render = wait(client.post('/api/renders', json=body))
                    download = client.get(f"/api/assets/{render['id']}/image.png")
                    self.assertEqual(download.status_code, 200)
                    output = np.asarray(Image.open(io.BytesIO(download.content)))
                    self.assertEqual(output.shape, (200, 300, 3))
                    placed = np.asarray(Image.open(store.directory(render['id']) / 'mask.png'))
                    normalized_bag = np.asarray(Image.open(store.directory(bag['id']) / 'normalized.png'))
                    np.testing.assert_array_equal(output[placed == 0], normalized_bag[placed == 0])
                    self.assertTrue(np.any(output != normalized_bag))
                    bundle_response = client.get(f"/api/assets/{render['id']}/project.zip")
                    bundle = zipfile.ZipFile(io.BytesIO(bundle_response.content))
                    self.assertIn('source-mask.png', bundle.namelist())
                    recipe = json.loads(bundle.read('recipe.json'))
                    self.assertTrue(recipe['synthetic'])
                    self.assertEqual(recipe['revision'], 5)
                    self.assertEqual(client.get('/api/assets/invalid/image.png').status_code, 422)
                    self.assertEqual(client.post('/api/assets', data={'role': 'threat'}, files={'file': ('bad.png', b'bad', 'image/png')}).status_code, 422)
                    self.assertEqual(client.post('/api/renders', json=dict(body, strength=2)).status_code, 422)
                    self.assertEqual(client.post('/api/renders', json=body, headers={'origin': 'https://example.com'}).status_code, 403)
                    second = wait(client.post('/api/colorizations', json=color_request))
                    self.assertEqual(second['id'], color['id'])
                    # Changed mask must invalidate both color cache and composition.
                    edited = source_mask.copy()
                    edited[:, 60:] = 0
                    mask_response = client.post('/api/masks', data={'source_id': threat['id']},
                        files={'file': ('edited.png', encoded(edited), 'image/png')})
                    self.assertEqual(mask_response.status_code, 200, mask_response.text)
                    edited_mask = mask_response.json()
                    self.assertEqual(client.post('/api/renders', json=dict(body, mask_id=edited_mask['id'])).status_code, 422)
                    changed = wait(client.post('/api/colorizations', json=dict(color_request, mask_id=edited_mask['id'])))
                    self.assertNotEqual(changed['id'], color['id'])
                    self.assertNotEqual(changed['mask_sha256'], color['mask_sha256'])
                    full = client.post('/api/masks', data={'source_id': threat['id']},
                        files={'file': ('full.png', encoded(np.full_like(source_mask, 255)), 'image/png')}).json()
                    self.assertEqual(client.post('/api/colorizations', json=dict(color_request, mask_id=full['id'])).status_code, 422)
                    other = client.post('/api/assets', data={'role': 'threat'},
                        files={'file': ('other.png', encoded(rgba), 'image/png')}).json()
                    self.assertEqual(client.post('/api/colorizations', json=dict(color_request, mask_id=other['mask']['id'])).status_code, 422)
                    self.assertEqual(client.post('/api/colorizations', json={'asset_id': threat['id']}).status_code, 422)
                    self.assertEqual(client.post('/api/segmentations', json={'asset_id': threat['id'], 'box': [-1,0,30,40]}).status_code, 422)
                    print('Real pipeline verified:', color['device'], '->', output.shape, 'PNG + ZIP')
            finally:
                store.STORAGE = previous
                os.environ.pop('BAGGAGE_STORAGE', None)


if __name__ == '__main__':
    unittest.main()
