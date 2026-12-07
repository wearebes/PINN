"""Formal p=4/p=6 flower scans: 505 R0/h values, 512 paired Sobol placements."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import time

import numpy as np
from scipy.stats import qmc
import h5py
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate.paper_geometry import geometry, set_lobes
from evaluate.shared import (
    central_difference_hkappa_from_phi9, load_model_from_checkpoint,
    predict_hkappa_full_batch, resolve_feature_transform,
)

RESOLUTIONS = (32, 64, 128, 256, 512)
MODELS = {}


def setup(lobes, threads):
    set_lobes(lobes)
    torch.set_num_threads(threads)
    for resolution in RESOLUTIONS:
        path = ROOT / f'out/{resolution}/cell_{resolution}_hgradient.pt'
        model, meta = load_model_from_checkpoint(path, device=torch.device('cpu'))
        transform, _ = resolve_feature_transform(model_path=path, explicit_path=None, checkpoint_meta=meta)
        assert transform['raw_feature_dim'] == 27
        MODELS[resolution] = (model, transform)


def evaluate(job):
    resolution, placements, output = job
    path = Path(output) / f'N{resolution:04d}.json'
    if path.exists():
        result = json.loads(path.read_text())
        assert result['n'] == resolution and result['placements'] == placements
        assert len(result['configurations']) == placements and len(result['rows']) == 6
        return resolution, result['seconds'], True
    start = time.monotonic()
    points = qmc.Sobol(3, scramble=True, seed=42).random_base2(9)[:placements]
    statistics = {key: np.zeros(4) for key in (0, *RESOLUTIONS)}
    configurations = []
    projected = fallback = 0
    max_residual = 0.
    for index, offset in enumerate(points):
        phi9, features, target, diagnostics, _ = geometry(resolution, offset)
        predictions = {0: central_difference_hkappa_from_phi9(phi9)}
        for train, (model, transform) in MODELS.items():
            predictions[train] = predict_hkappa_full_batch(
                model, features, transform=transform, device=torch.device('cpu'))
        entry = {'placement': index, 'samples': len(target)}
        for key, prediction in predictions.items():
            error = prediction - target
            assert np.isfinite(error).all()
            squares = float(error @ error)
            absolute = float(abs(error).sum())
            statistics[key][:3] += [len(error), squares, absolute]
            statistics[key][3] = max(statistics[key][3], float(abs(error).max()))
            entry[str(key)] = {'mse': squares / len(error), 'mae': absolute / len(error)}
        configurations.append(entry)
        projected += diagnostics['projected']
        fallback += diagnostics['fallback']
        max_residual = max(max_residual, diagnostics['residual'])
    rows = [{'method': 'NN' if key else 'FD', 'train_n': key, 'r_over_h': resolution,
             'sobol_positions': placements, 'sample_count': int(count),
             'mse': squares / count, 'mae': absolute / count, 'maxae': maximum}
            for key, (count, squares, absolute, maximum) in statistics.items()]
    payload = {'n': resolution, 'placements': placements, 'seconds': time.monotonic() - start,
               'projected_points': projected, 'fallback_points': fallback,
               'max_projection_residual': max_residual, 'rows': rows, 'configurations': configurations}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)
    return resolution, payload['seconds'], False


def main(args):
    output = ROOT / f'out/paper/flower_resolution/p{args.p}'
    output.mkdir(parents=True, exist_ok=True)
    ratios = args.n or list(range(8, 513))
    provenance = {'geometry': {'R0': 1, 'A': .25, 'p': args.p},
                  'field': 'signed Euclidean distance; no reinitialization',
                  'target': 'float32 h*kappa at closest interface point',
                  'precision': 'float64 geometry; float32 phi9/features and forward; float64 metrics',
                  'sampling': {'n': list(range(8, 513)), 'placements': 512, 'sobol_dimensions': 3,
                               'seed': 42, 'rotation': 'pi/2*w', 'translation': 'h*(u-.5,v-.5)'},
                  'models': {}, 'sources': {}}
    for resolution in RESOLUTIONS:
        path = ROOT / f'out/{resolution}/cell_{resolution}_hgradient.pt'
        provenance['models'][str(resolution)] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    for path in [Path(__file__), ROOT / 'evaluate/paper_geometry.py', ROOT / 'evaluate/shared.py']:
        provenance['sources'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = output / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == provenance, 'Resume contract changed'
    else:
        manifest.write_text(json.dumps(provenance, indent=2))
    jobs = [(ratio, 512, str(output)) for ratio in ratios]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(args.p, args.threads)) as pool:
        for count, (ratio, seconds, reused) in enumerate(pool.map(evaluate, jobs), 1):
            print(f'p={args.p} R0/h={ratio} seconds={seconds:.2f} completed={count}/{len(jobs)} reused={reused}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p', type=int, choices=(4, 6), required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--n', type=int, nargs='+', help='Evaluate selected ratios; full command resumes all 505.')
    main(parser.parse_args())
