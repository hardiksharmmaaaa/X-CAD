"""Small analytic checks for projection geometry, TIFF layout, and false color."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / '.project_deps'))
import numpy as np
import tifffile
from ct_tiff_projections import load_volume, project
from data_projection_colorization import colorize


class ProjectionChecks(unittest.TestCase):
    def test_uniform_slab_and_beer_lambert(self):
        mu = np.full((3, 4, 5), 0.2, dtype=np.float32)
        a, t, mask, meta = project(mu, mu > 0, (2, 3, 4))
        np.testing.assert_allclose(a, 4.0)
        np.testing.assert_allclose(t, np.exp(-4), rtol=1e-6)
        self.assertTrue(mask.all())
        self.assertEqual(meta['detector_pixel_spacing'], [2., 3.])

    def test_rotation_preserves_integrated_mass(self):
        mu = np.zeros((9, 11, 13), dtype=np.float32)
        mu[2:7, 3:8, 4:9] = 0.25
        a, _, mask, _ = project(mu, mu > 0, (1, 1, 1), (0, 90, 0))
        self.assertAlmostEqual(float(a.sum()), float(mu.sum()), places=4)
        self.assertTrue(mask.any())

    def test_singleton_export_and_real_channel_rejection(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / 'volume.tif'
            raw = np.arange(60, dtype=np.float16).reshape(3, 4, 5, 1)
            tifffile.imwrite(path, raw, photometric='minisblack')
            actual, info = load_volume(path, axes='ZYX')
            np.testing.assert_array_equal(actual, raw[..., 0])
            self.assertEqual(info['removed_singleton_axes'], [3])
            tifffile.imwrite(path, np.ones((3, 4, 5, 2), dtype=np.float32), photometric='minisblack')
            with self.assertRaises(ValueError):
                load_volume(path, axes='ZYX')

    def test_proxy_is_independent_of_uniform_material_thickness(self):
        values = np.zeros((4, 4, 8), dtype=np.float32)
        values[0, :, :2] = 0.5
        values[1, :, :6] = 0.5
        values[2, :, :4] = 2.0
        mu = values * 0.1
        a, _, _, _ = project(mu, values > 0, (1, 1, 1))
        second, _, _, _ = project(mu * values, values > 0, (1, 1, 1))
        proxy = np.divide(second, a, out=np.zeros_like(a), where=a > 0)
        np.testing.assert_allclose(proxy[:2], 0.5)
        np.testing.assert_allclose(proxy[2], 2.0)
        rgb = colorize(a, proxy)
        np.testing.assert_array_equal(rgb[3], 255)
        self.assertEqual(rgb.shape, (4, 4, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.all(rgb[1].mean(axis=-1) < rgb[0].mean(axis=-1)))


if __name__ == '__main__':
    unittest.main()
