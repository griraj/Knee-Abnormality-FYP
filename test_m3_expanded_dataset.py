from pathlib import Path
import tempfile
import unittest
import pandas as pd
from m3_expanded_dataset import DATA_TARGETS, DATA_PLANES, map_expanded_training_inputs


class ExpandedDatasetTests(unittest.TestCase):
    def prepare(self, directory, omit_expert_plane=False):
        root = Path(directory) / 'input'
        root.mkdir()
        pool = Path(directory) / 'pools'
        pool.mkdir()
        studies = ['g0', 'g1', 'g2', 'weak_complete', 'weak_incomplete']
        pd.DataFrame({'StudyInstanceUID': studies}).to_csv(root / 'train.csv', index=False)
        metadata = []
        for study in studies:
            for plane in DATA_PLANES:
                if study == 'weak_incomplete' and plane == 'Coronal':
                    continue
                if omit_expert_plane and study == 'g0' and plane == 'Coronal':
                    continue
                series = f'{study}_{plane}'
                folder = root / 'train_series' / study / series
                folder.mkdir(parents=True)
                (folder / 'one.dcm').write_bytes(b'folder-mapping fixture; not decoded')
                metadata.append({'StudyInstanceUID': study, 'SeriesInstanceUID': series,
                                 'Anatomical_Plane': plane, 'Fluid_Sensitive': 1})
        pd.DataFrame(metadata).to_csv(root / 'train_series.csv', index=False)
        for fold in range(3):
            rows = []
            for study in studies:
                if study == f'g{fold}':
                    continue
                expert = study.startswith('g')
                row = {'StudyInstanceUID': study, 'label_source': 'expert' if expert else 'report_weak',
                       'loss_weight': 1.0 if expert else 0.25, **{target: 0 for target in DATA_TARGETS}}
                if not expert:
                    row['Fracture'] = float('nan')
                rows.append(row)
            pd.DataFrame(rows).to_csv(pool / f'fold_{fold}_training_labels_PRIVATE.csv', index=False)
        return root, pool

    def test_missing_weak_planes_are_counted_and_unknowns_preserved(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root, pool = self.prepare(directory)
            output = Path(directory) / 'output'
            result = map_expanded_training_inputs(root, pool, output)
            self.assertTrue(result.expert_train.eq(2).all())
            self.assertTrue(result.usable_weak_train.eq(1).all())
            self.assertTrue(result.weak_missing_plane_exclusions.eq(1).all())
            for fold in range(3):
                frame = pd.read_csv(output / f'fold_{fold}_image_training_manifest_PRIVATE.csv')
                self.assertNotIn(f'g{fold}', set(frame.StudyInstanceUID))
                self.assertTrue(frame.loc[frame.label_source.eq('report_weak'), 'Fracture'].isna().all())

    def test_missing_expert_plane_fails_instead_of_changing_cohort(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root, pool = self.prepare(directory, omit_expert_plane=True)
            with self.assertRaisesRegex(ValueError, 'expert study'):
                map_expanded_training_inputs(root, pool, Path(directory) / 'output')


if __name__ == '__main__':
    unittest.main()
