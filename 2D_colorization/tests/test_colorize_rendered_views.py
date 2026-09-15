"""Regression checks for screenshot extraction and safe batch output."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from colorization.screenshots import colorize_render, read_render, run


class RenderedViewChecks(unittest.TestCase):
    def test_black_canvas_removes_text_and_preserves_ring_hole(self):
        rgb = np.zeros((100, 120, 3), dtype=np.uint8)
        rgb[25:80, 35:85] = 160
        rgb[40:65, 48:72] = 0
        rgb[4:8, 4:30] = 255
        rgb[90:94, 3:8] = (255, 0, 0)
        original = rgb.copy()
        gray, colored, mask, info = colorize_render(rgb)
        expected = np.zeros(rgb.shape[:2], dtype=bool)
        expected[25:80, 35:85] = True
        expected[40:65, 48:72] = False
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(rgb, original)
        self.assertEqual(gray[30, 40], 160)
        np.testing.assert_array_equal(colored[50, 60], [255, 255, 255])
        np.testing.assert_array_equal(colored[5, 5], [255, 255, 255])
        self.assertGreater(int(colored[30, 40, 2]), int(colored[30, 40, 0]))
        self.assertEqual(info['foreground_pixels'], int(expected.sum()))

    def test_gray_panel_keeps_disconnected_slices_and_excludes_viewer_ui(self):
        rgb = np.full((180, 240, 3), 48, dtype=np.uint8)
        rgb[10:, 70:170] = 0
        rgb[35:70, 90:130] = 180
        # The lower legitimate slice extends into the footer band. Retain it
        # because its connected component begins above the annotation band.
        rgb[145:174, 90:130] = 120
        rgb[171:175, 145:165] = 255
        rgb[5:9, 4:30] = 255
        rgb[150:, 210:] = 0
        rgb[157:167, 220:225] = 255
        gray, colored, mask, info = colorize_render(rgb)
        expected = np.zeros(rgb.shape[:2], dtype=bool)
        expected[35:70, 90:130] = True
        expected[145:174, 90:130] = True
        np.testing.assert_array_equal(mask, expected)
        self.assertTrue(mask[173, 100])
        self.assertFalse(mask[172, 150])
        self.assertFalse(mask[160, 222])
        np.testing.assert_array_equal(colored[20, 20], [255, 255, 255])
        self.assertIn('gray canvas', info['extraction_method'])

    def test_invalid_images_and_parameters_are_rejected(self):
        valid = np.full((8, 9, 3), 128, dtype=np.uint8)
        for invalid in (np.ones((8, 9), dtype=np.uint8), valid.astype(np.float32),
                        np.ones((8, 9, 4), dtype=np.uint8)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    colorize_render(invalid)
        for threshold in (-1, 255, float('nan'), float('inf')):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    colorize_render(valid, threshold=threshold)
        for color in ((1, 2), (1, 2, 256), (1, -1, 2), (1, 2, float('nan'))):
            with self.subTest(color=color):
                with self.assertRaises(ValueError):
                    colorize_render(valid, color=color)

    def test_empty_black_or_gray_viewer_has_no_object(self):
        for rgb in (np.zeros((50, 70, 3), dtype=np.uint8),
                    np.full((50, 70, 3), 48, dtype=np.uint8)):
            with self.assertRaises(ValueError):
                colorize_render(rgb)
        gray_with_empty_panel = np.full((80, 100, 3), 48, dtype=np.uint8)
        gray_with_empty_panel[10:60, 20:80] = 0
        with self.assertRaises(ValueError):
            colorize_render(gray_with_empty_panel)

    def test_volume_rejection_and_preflight_leave_no_output(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            folder = Path(temporary)
            data = folder / 'input'
            data.mkdir()
            volume = data / 'volume.tif'
            frames = [Image.fromarray(np.full((12, 14), n, dtype=np.uint8)) for n in (40, 80, 120)]
            frames[0].save(volume, save_all=True, append_images=frames[1:])
            with self.assertRaises(ValueError):
                read_render(volume)
            output = folder / 'output'
            with self.assertRaises(ValueError):
                run(data, output)
            self.assertFalse(output.exists())

    def test_batch_overwrite_and_nested_output_protection(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            folder = Path(temporary)
            data = folder / 'input'
            data.mkdir()
            Image.new('RGB', (40, 40), (100, 100, 100)).save(data / 'a.png')
            output = folder / 'output'
            output.mkdir()
            sentinel = output / 'keep.txt'
            sentinel.write_text('existing result', encoding='utf-8')
            with self.assertRaises(ValueError):
                run(data, output)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'existing result')
            self.assertEqual([p.name for p in output.iterdir()], ['keep.txt'])
            for nested in (data, data / 'nested'):
                with self.assertRaises(ValueError):
                    run(data, nested)
            invalid_output = folder / 'invalid_parameters'
            with self.assertRaises(ValueError):
                run(data, invalid_output, threshold=float('nan'))
            self.assertFalse(invalid_output.exists())


if __name__ == '__main__':
    unittest.main()
