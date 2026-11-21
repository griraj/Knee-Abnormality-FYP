"""Map validated fold-specific labels to actual three-plane MRI inputs.

No report text is read here. Unknown targets stay NaN. Output manifests are private.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA_TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA",
                "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
DATA_PLANES = ['Sagittal', 'Coronal', 'Axial']


def map_expanded_training_inputs(root, pool_dir, output):
    root, pool_dir, output = Path(root), Path(pool_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    folds = [pd.read_csv(pool_dir / f'fold_{f}_training_labels_PRIVATE.csv',
                         dtype={'StudyInstanceUID': str}) for f in range(3)]
    selected_ids = set().union(*(set(frame.StudyInstanceUID) for frame in folds))
    source = pd.read_csv(root / 'train.csv', usecols=['StudyInstanceUID'], dtype=str)
    if not selected_ids.issubset(set(source.StudyInstanceUID)):
        raise ValueError('Training labels reference a study outside the competition input')
    series = pd.read_csv(root / 'train_series.csv', dtype={'StudyInstanceUID': str, 'SeriesInstanceUID': str})
    series = series.loc[series.StudyInstanceUID.isin(selected_ids) & series.Anatomical_Plane.isin(DATA_PLANES)].copy()
    series['Fluid_Sensitive'] = pd.to_numeric(series.Fluid_Sensitive, errors='coerce').fillna(0)
    paths, slice_counts = [], []
    for row in series.itertuples(index=False):
        folder = root / 'train_series' / row.StudyInstanceUID / row.SeriesInstanceUID
        count = sum(1 for path in folder.glob('*.dcm') if path.is_file()) if folder.is_dir() else 0
        paths.append(str(folder) if count else None)
        slice_counts.append(count)
    series['path'], series['slices'] = paths, slice_counts
    series = series.loc[series.slices.gt(0)].sort_values(
        ['StudyInstanceUID', 'Anatomical_Plane', 'Fluid_Sensitive', 'slices', 'SeriesInstanceUID'],
        ascending=[True, True, False, False, True])
    series = series.drop_duplicates(['StudyInstanceUID', 'Anatomical_Plane'])
    mapping = pd.DataFrame({'StudyInstanceUID': sorted(selected_ids)})
    for plane in DATA_PLANES:
        plane_series = series.loc[series.Anatomical_Plane.eq(plane), ['StudyInstanceUID', 'path', 'slices']].rename(
            columns={'path': f'{plane}_Path', 'slices': f'{plane}_Slices'})
        mapping = mapping.merge(plane_series, on='StudyInstanceUID', how='left', validate='one_to_one')
    usable = mapping[[f'{plane}_Path' for plane in DATA_PLANES]].notna().all(axis=1)
    mapping['all_planes_available'] = usable
    mapping.to_csv(output / 'series_mapping_PRIVATE.csv', index=False)
    results = []
    for fold, frame in enumerate(folds):
        if frame.StudyInstanceUID.duplicated().any():
            raise ValueError('Duplicate training studies')
        merged = frame.merge(mapping, on='StudyInstanceUID', how='left', validate='one_to_one')
        excluded = merged.loc[~merged.all_planes_available.fillna(False)].copy()
        # A missing expert training study would silently change the evaluation protocol.
        if excluded.label_source.eq('expert').any():
            raise ValueError('An expert study lacks required image planes')
        kept = merged.loc[merged.all_planes_available.fillna(False)].copy()
        kept.to_csv(output / f'fold_{fold}_image_training_manifest_PRIVATE.csv', index=False)
        excluded.to_csv(output / f'fold_{fold}_missing_plane_exclusions_PRIVATE.csv', index=False)
        results.append({'fold': fold, 'expert_train': int(kept.label_source.eq('expert').sum()),
                        'usable_weak_train': int(kept.label_source.eq('report_weak').sum()),
                        'weak_missing_plane_exclusions': len(excluded),
                        'observed_training_targets': int(kept[DATA_TARGETS].notna().sum().sum())})
    pd.DataFrame(results).to_csv(output / 'expanded_cohort_summary.csv', index=False)
    (output / 'scope_and_limitations.json').write_text(json.dumps({
        'supported_outputs': DATA_TARGETS,
        'excluded_unsupported_proposal_findings': ['PCL', 'LCL', 'infrapatellar fat-pad injury', 'synovial plica', 'general cysts'],
        'ground_truth': 'Expert labels remain limited to the original cohort; report labels are weak supervision.',
        'validation': 'Held-out expert labels only; train-fold-calibrated weak-label gates.',
        'image_checks': 'Folder/plane/slice availability checked; pixel decoding is checked on dataset access.',
        'remaining': 'An expanded-cohort image-model experiment must use these same per-fold manifests for both arms.'
    }, indent=2))
    return pd.DataFrame(results)


class ExpandedMRIDataset:
    """Torch-compatible dataset: (uint8 planes/slices, masked targets, source weight).

    Supports the same 8x224 baseline preprocessing without embedding report text.
    Treat nonfinite targets as unknown in the loss, never as negatives.
    """
    def __init__(self, manifest):
        self.frame = manifest.reset_index(drop=True).copy()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        import torch
        import pydicom
        from PIL import Image
        row = self.frame.iloc[index]
        images = np.zeros((3, 8, 224, 224), dtype=np.uint8)
        for plane_index, plane in enumerate(DATA_PLANES):
            ordered = []
            for path in Path(row[f'{plane}_Path']).glob('*.dcm'):
                header = pydicom.dcmread(path, stop_before_pixels=True)
                if not hasattr(header, 'InstanceNumber'):
                    raise ValueError('Missing slice ordering metadata')
                ordered.append((int(header.InstanceNumber), path))
            ordered.sort(key=lambda item: (item[0], item[1].name))
            if not ordered:
                raise ValueError('No DICOM slices in selected series')
            for slot, selected in enumerate(np.linspace(0, len(ordered)-1, 8).round().astype(int)):
                ds = pydicom.dcmread(ordered[selected][1])
                pixels = ds.pixel_array.astype(np.float32)
                pixels = pixels * float(getattr(ds, 'RescaleSlope', 1)) + float(getattr(ds, 'RescaleIntercept', 0))
                if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
                    pixels = pixels.max() - pixels
                low, high = np.percentile(pixels, [1, 99])
                if not np.isfinite(pixels).all() or high <= low:
                    raise ValueError('Invalid MRI intensities')
                pixels = (np.clip((pixels-low)/(high-low), 0, 1)*255).astype(np.uint8)
                images[plane_index, slot] = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))
        targets = row[DATA_TARGETS].to_numpy(dtype=np.float32)
        return torch.from_numpy(images), torch.from_numpy(targets), torch.tensor(float(row.loss_weight))
