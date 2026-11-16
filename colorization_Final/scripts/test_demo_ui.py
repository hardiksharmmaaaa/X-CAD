"""Run with the demo's Python environment: python scripts/test_demo_ui.py."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from threat_colorization import demo_ui


class MetricTests(unittest.TestCase):
    def test_percentage_measures_only_foreground(self):
        target = np.full((2, 2, 3), [255, 0, 0], dtype=np.uint8)
        mask = np.array([[True, True], [False, False]])
        prediction = target.copy()
        prediction[1] = 0
        self.assertEqual(demo_ui.reconstruction_metrics(target, prediction, mask)['chroma_match_percent'], 100)
        prediction[0, 0] = [0, 0, 255]
        metric = demo_ui.reconstruction_metrics(target, prediction, mask)
        self.assertEqual(metric['chroma_match_percent'], 50)
        self.assertIsNone(metric['calibrated_confidence'])

    def test_unaligned_or_empty_target_rejected(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            demo_ui.reconstruction_metrics(image, image, np.zeros((2, 2), dtype=bool))
        with self.assertRaises(ValueError):
            demo_ui.reconstruction_metrics(image, image[:1], np.ones((2, 2), dtype=bool))


class DemoTests(unittest.TestCase):
    def assert_clean(self, app):
        self.assertEqual([x.value for x in app.exception], [])
        self.assertEqual([x.value for x in app.error], [])

    def test_live_workflow_and_metrics(self):
        with patch.object(demo_ui, 'predict', wraps=demo_ui.predict) as inference:
            app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=180).run()
            self.assert_clean(app)
            self.assertEqual(inference.call_count, 0)
            app.button(key='knife_ct_view_next').click().run()
            self.assertEqual(inference.call_count, 0)
            app.button(key='knife_run').click().run()
            self.assert_clean(app)
            self.assertEqual(inference.call_count, 2)
            self.assertFalse(any(m.label in ('CT color accuracy', 'Calibrated confidence') for m in app.metric))
            saved = app.session_state['knife_result']['key']
            app.checkbox(key='knife_compare').check().run()
            app.checkbox(key='knife_overlay').check().run()
            self.assertEqual(inference.call_count, 2)
            app.button(key='knife_ct_view_next').click().run()
            self.assertEqual(app.session_state['knife_result']['key'], saved)
            self.assertTrue(any('previous result' in warning.value for warning in app.warning))
            app.radio(key='knife_task').set_value('X-ray reconstruction').run()
            self.assertEqual(inference.call_count, 2)
            app.button(key='knife_run').click().run()
            self.assert_clean(app)
            self.assertEqual(inference.call_count, 4)
            metrics = app.session_state['knife_result']['metrics']['scratch']
            self.assertTrue(0 <= metrics['chroma_match_percent'] <= 100)
            self.assertTrue(any(m.label.startswith('Chroma match') and m.value.endswith('%') for m in app.metric))
            next(s for s in app.selectbox if s.label == 'Threat').set_value('wrench').run()
            self.assert_clean(app)
            self.assertEqual(app.selectbox(key='wrench_model').value, 'transfer')
            self.assertEqual(inference.call_count, 4)
            app.button(key='wrench_run').click().run()
            self.assert_clean(app)
            self.assertEqual(inference.call_count, 6)
            app.checkbox(key='wrench_show_reference').check().run()
            self.assert_clean(app)
            self.assertEqual(inference.call_count, 6)
            app.radio(key='wrench_source').set_value('Upload image').run()
            self.assertTrue(app.button(key='wrench_run').disabled)
            self.assertTrue(any('previous result' in warning.value for warning in app.warning))
            self.assert_clean(app)
            next(c for c in app.checkbox if c.label == 'Open syringe prototype').check().run()
            self.assert_clean(app)
            self.assertTrue(any('No local syringe validation' in warning.value for warning in app.warning))


if __name__ == '__main__':
    unittest.main(verbosity=2)
