"""Regression checks using the project's existing images and checkpoints."""
import base64
import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
from app.main import app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.samples = cls.client.get('/sample-images').json()

    def sample_files(self, kind):
        sample = self.samples[kind][0]
        image = self.client.get(sample['image']).content
        files = {'image': ('sample.png', image, 'image/png')}
        if sample['mask']:
            mask = self.client.get(sample['mask']).content
            self.assertEqual(Image.open(io.BytesIO(image)).size, Image.open(io.BytesIO(mask)).size)
            files['mask'] = ('mask.png', mask, 'image/png')
        return files, Image.open(io.BytesIO(image)).size

    def test_real_inference(self):
        for kind, model in [('ct', 'pocket_knife_fresh_42'), ('xray', 'knife_finetune')]:
            with self.subTest(kind=kind, model=model):
                files, size = self.sample_files(kind)
                response = self.client.post('/colorize', files=files, data={'model_type': model})
                self.assertEqual(response.status_code, 200, response.text[:300])
                result = Image.open(io.BytesIO(base64.b64decode(response.json()['colorized_image'])))
                self.assertEqual(result.size, size)

    def test_wrench_uses_locked_specialist_and_preserves_background(self):
        catalog = self.client.get('/models').json()
        self.assertEqual(catalog['defaults_by_threat']['wrench'], 'wrench_transfer_42')
        sample = next(row for row in self.samples['ct'] if row.get('threat') == 'wrench')
        image = self.client.get(sample['image']).content
        response = self.client.post('/colorize', files={'image': ('wrench.png', image, 'image/png')},
                                    data={'model_type': 'wrench_transfer_42'})
        self.assertEqual(response.status_code, 200, response.text[:300])
        result = response.json()
        self.assertEqual(result['metadata']['checkpoint_sha256'],
                         '0798955e2e8f4342cd3170cf584a9c55266507939733b7ce9fe1399567260721')
        from app.main import cleaned_ct_mask
        rgb = np.asarray(Image.open(io.BytesIO(image)).convert('RGB'))
        mask = cleaned_ct_mask(rgb)
        output = np.asarray(Image.open(io.BytesIO(base64.b64decode(result['colorized_image']))))
        np.testing.assert_array_equal(output[~mask], rgb[~mask])
        self.assertTrue(np.any(output[mask] != rgb[mask]))

    def test_download(self):
        files, size = self.sample_files('xray')
        response = self.client.post('/colorize/file', files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['content-type'], 'image/png')
        self.assertEqual(Image.open(io.BytesIO(response.content)).size, size)

    def test_invalid_upload_is_client_error(self):
        response = self.client.post('/colorize', files={'image': ('bad.png', b'bad', 'image/png')})
        self.assertEqual(response.status_code, 400)

    def test_wrong_threat_model_is_rejected(self):
        response = self.client.post('/colorize', files={'image': ('bad.png', b'bad', 'image/png')},
                                    data={'model_type': 'pocket_knife_fresh_42', 'threat': 'wrench'})
        self.assertEqual(response.status_code, 400)
        self.assertIn('does not match', response.json()['detail'])

    def test_unknown_model_is_rejected(self):
        response = self.client.post('/colorize', files={'image': ('bad.png', b'bad', 'image/png')},
                                    data={'model_type': '../models'})
        self.assertEqual(response.status_code, 404)

    def test_manual_mask_required_when_auto_disabled(self):
        files, _ = self.sample_files('ct')
        files.pop('mask', None)
        response = self.client.post('/colorize', files=files, data={'use_auto_mask': 'false'})
        self.assertEqual(response.status_code, 400)

    def test_browser_upload_preflight(self):
        from app.main import os
        origin = os.environ.get('CORS_ORIGINS', 'http://localhost:3000').split(',')[0].strip()
        response = self.client.options('/colorize', headers={
            'Origin': origin,
            'Access-Control-Request-Method': 'POST',
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['access-control-allow-origin'], origin)

    def test_unconfigured_browser_origin_is_rejected(self):
        response = self.client.options('/colorize', headers={
            'Origin': 'https://unconfigured.invalid',
            'Access-Control-Request-Method': 'POST',
        })
        self.assertEqual(response.status_code, 400)
        self.assertNotIn('access-control-allow-origin', response.headers)
