"""Formal N32 input ablation on the paper's circular and reinitialized flower fields."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.stats import qmc
import h5py  # Load the existing NumPy/HDF5 runtime before PyTorch on this host.
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate.paper_geometry import _circle_features
from evaluate.shared import (
    central_difference_hkappa_from_phi9, compute_metrics, load_model_from_checkpoint,
    predict_hkappa_full_batch, resolve_feature_transform,
)
from train_generate.features import local_normal_features
from train_generate.geometry_core import interface_indices
from testdata_generate.generate import _append_case_iter, _empty_store, build_flower_phi0
from testdata_generate.reinit import LevelSetReinitializer

OUTPUT = ROOT / 'out/paper/feature_ablation'
MODEL_NAMES = {9: 'phi9', 11: 'hcenter_normal', 15: 'hlocal_normal', 19: 'hcross_normal', 27: 'hgradient'}
Q_VALUES = np.unique(np.r_[np.geomspace(1.6, 253.5, 33), [13.5, 29.5, 61.5, 125.5, 253.5]])


def load_models():
    models = {}
    for dim, suffix in MODEL_NAMES.items():
        path = ROOT / f'out/32/cell_32_{suffix}.pt'
        model, meta = load_model_from_checkpoint(path, device=torch.device('cpu'))
        transform, _ = resolve_feature_transform(model_path=path, explicit_path=None, checkpoint_meta=meta)
        assert transform['raw_feature_dim'] == dim
        models[dim] = (model, transform, hashlib.sha256(path.read_bytes()).hexdigest())
    return models


def metric_rows(models, phi9, raw27, target, metadata):
    cross = (1, 3, 4, 5, 7)
    features = {
        9: raw27[:, :9],
        11: raw27[:, list(range(9)) + [13, 22]],
        15: np.concatenate([raw27[:, :9], local_normal_features(phi9)], axis=1),
        19: raw27[:, list(range(9)) + [9 + i for i in cross] + [18 + i for i in cross]],
        27: raw27,
    }
    predictions = {'FD': central_difference_hkappa_from_phi9(phi9)}
    for dim, (model, transform, _) in models.items():
        predictions[dim] = np.concatenate([
            predict_hkappa_full_batch(model, features[dim][lo:lo + 32768],
                                     transform=transform, device=torch.device('cpu'))
            for lo in range(0, len(target), 32768)
        ])
    rows = []
    for dim, prediction in predictions.items():
        assert len(prediction) == len(target) and np.isfinite(prediction).all()
        rows.append({**metadata, 'method': 'FD' if dim == 'FD' else f'{dim}D train 32',
                     'train_N': 0 if dim == 'FD' else 32, 'input_dim': 0 if dim == 'FD' else dim,
                     'checkpoint_sha256': '' if dim == 'FD' else models[dim][2],
                     'samples': len(target), **compute_metrics(prediction, target)})
    return rows


def circle_test(models):
    offsets = qmc.Sobol(d=2, scramble=True, seed=42).random_base2(8)
    rows = []
    for q in Q_VALUES:
        pairs = [_circle_features(float(q), offset) for offset in offsets]
        phi9 = np.concatenate([pair[0] for pair in pairs])
        raw = np.concatenate([pair[1] for pair in pairs])
        target = np.full(len(raw), 1 / float(q), dtype=np.float64)
        rows.extend(metric_rows(models, phi9, raw, target,
                                {'field': 'sdf', 'R': 1., 'h': 1 / float(q),
                                 'r_over_h': float(q), 'sobol_positions': 256}))
        print(f'Circle R/h={q:.6g}, samples={len(target)}', flush=True)
    return rows


def flower_test(models):
    rows = []
    h = 1 / 256
    for case, (family, a) in enumerate([('smooth', .05), ('acute', .075)]):
        b, p = .15, 3
        local_n = int(np.ceil(2 * (a + b + 2 * h) / h))
        length = local_n * h / 2
        x = -length + (np.arange(local_n, dtype=np.float64) + .5) * h
        X, Y = np.meshgrid(x, x, indexing='ij')
        phi0 = build_flower_phi0(X, Y, a, b, p)
        phi = phi0.copy()
        nodes = interface_indices(phi0)
        solver = LevelSetReinitializer(indexing='ij', cfl=.5, eps_weno=1e-6,
                                      eps_sign_factor=2.5, sign_mode='frozen_phi0',
                                      time_order=3, space_order=5)
        target0 = None
        for step in range(31):
            if step:
                phi = solver.reinitialize(phi, h, 1, sign_reference=phi0)
            assert np.array_equal(interface_indices(phi), nodes)
            store = _empty_store()
            _append_case_iter(store, phi=phi, phi0=phi0, X=X, Y=Y, h=h, a=a, b=b, p=p,
                              case_id=case, iteration=step, rho_model=256,
                              scale_h=True, augment_gradient=True)
            target = store['hkappa_target'][0]
            if target0 is None:
                target0 = target.copy()
            assert np.array_equal(target, target0)
            rows.extend(metric_rows(models, store['phi9'][0], store['features'][0], target,
                                    {'family': family, 'step': step, 'h': h, 'a': a, 'b': b, 'p': p,
                                     'local_grid_cells': local_n, 'L': length, 'sign_mode': 'frozen_phi0'}))
        print(f'Flower {family}, 31 steps, {len(nodes)} samples/step', flush=True)
    return rows


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(threads):
    torch.set_num_threads(threads)
    models = load_models()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {'models': {str(dim): {'path': str(ROOT / f'out/32/cell_32_{MODEL_NAMES[dim]}.pt'),
                                    'sha256': values[2]} for dim, values in models.items()},
                'grid_convention': 'cell_count_cell_centres',
                'precision': 'float64 geometry; float32 features and forward; float64 metrics',
                'circle': {'R': 1, 'r_over_h': Q_VALUES.tolist(), 'sobol_positions': 256, 'seed': 42},
                'flower': {'h': 1 / 256, 'steps': list(range(31)), 'cfl': .5,
                           'eps_sign_factor': 2.5, 'eps_weno': 1e-6, 'sign_mode': 'frozen_phi0',
                           'time_order': 3, 'space_order': 5},
                'sources': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [
                    Path(__file__), ROOT / 'evaluate/paper_geometry.py',
                    ROOT / 'testdata_generate/generate.py', ROOT / 'testdata_generate/reinit.py',
                    ROOT / 'train_generate/features.py', ROOT / 'evaluate/shared.py']}}
    path = OUTPUT / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Existing evaluation has a different source/model contract'
    else:
        path.write_text(json.dumps(manifest, indent=2))
    for name, evaluate in [('circle', circle_test), ('flower', flower_test)]:
        path = OUTPUT / f'{name}_metrics.csv'
        if path.exists():
            print(f'Reuse {path}', flush=True)
            continue
        rows = evaluate(models)
        assert len(rows) == (37 * 6 if name == 'circle' else 31 * 2 * 6)
        write_csv(path, rows)
        print(f'Completed {path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4)
    main(parser.parse_args().threads)
