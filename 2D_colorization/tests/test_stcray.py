import unittest
from pathlib import Path

from colorization.stcray import acquisition_group, Components, isolate_and_deduplicate, assign_splits


class STCrayChecks(unittest.TestCase):
    def test_group_ignores_pose_clutter_and_case(self):
        a = acquisition_group(Path('Wrench01_B4_L1_C1_Loc1_phi1_th1_1.jpg'), 'train')
        b = acquisition_group(Path('wrench1_B4_L9_C8_Loc2_phi2_th1_4.jpg'), 'test')
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            acquisition_group(Path('unknown.jpg'), 'train')
        self.assertEqual(acquisition_group(Path('Explosive/free-text.jpg'), 'test'),
                         'test-unresolved:explosive')

    def test_test_overlap_excludes_whole_training_component(self):
        rows = [dict(image='test', original_group='b', source_split='test', sha256='same', error=''),
                dict(image='train-copy', original_group='a', source_split='train', sha256='same', error=''),
                dict(image='train-related', original_group='a', source_split='train', sha256='different', error='')]
        components = Components()
        components.union('a', 'b')
        kept, excluded = isolate_and_deduplicate(rows, components)
        self.assertEqual([r['image'] for r in kept], ['test'])
        self.assertEqual(len(excluded), 2)

    def test_split_keeps_groups_and_test_intact(self):
        rows = [dict(category=c, group_id=f'{c}:{g}', source_split='train')
                for c in ('one', 'two') for g in range(4) for _ in range(3)]
        rows.append(dict(category='one', group_id='test', source_split='test'))
        assign_splits(rows, 42)
        for group in {r['group_id'] for r in rows}:
            self.assertEqual(len({r['split'] for r in rows if r['group_id'] == group}), 1)
        self.assertEqual(rows[-1]['split'], 'test')
        self.assertEqual({r['split'] for r in rows if r['category'] == 'two'}, {'train', 'val'})

    def test_singleton_class_stays_in_training(self):
        rows = [dict(category='singleton', group_id='shared', source_split='train'),
                dict(category='other', group_id='shared', source_split='train'),
                dict(category='other', group_id='other', source_split='train')]
        assign_splits(rows, 42)
        self.assertEqual(rows[0]['split'], 'train')
        self.assertEqual(rows[1]['split'], 'train')
        self.assertEqual(rows[2]['split'], 'val')


if __name__ == '__main__':
    unittest.main()
