"""Independent phone recordings. Never use these videos to fit or select the model."""
import csv
import hashlib
import numpy as np
from utils.clips import DATA, RESULTS, CLASSES, clips, raw_path, save_rows
from utils.model import design, load_model
from scripts.p1_2_post_processing import process
from scripts.p4_predict import evaluate, selected

FOLDER = DATA / 'recorded'
OUT = RESULTS / 'recorded'


def digest(path):
    with np.load(path, allow_pickle=False) as values:
        xyz = values['xyz']
    return hashlib.sha256(xyz.tobytes()).digest()


def recordings():
    with (FOLDER / 'clips.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    expected = {(k, v) for k in CLASSES for v in ('front', 'side')}
    if len(rows) != len(expected) or {(r['action'], r['view']) for r in rows} != expected:
        raise ValueError('Expected one recording per exercise and camera angle')
    seen = {digest(raw_path(r)) for r in clips()}
    items = []
    for r in rows:
        name = r['action'] + '_' + r['view']
        path = FOLDER / (name + '.npz')
        fingerprint = digest(path)
        if name != r['name'] or fingerprint in seen:
            raise ValueError('Unexpected or duplicate pose sequence: ' + name)
        seen.add(fingerprint)
        with np.load(path, allow_pickle=False) as data:
            if data['xyz'].shape != (int(r['frames']), 33, 3):
                raise ValueError('Check frame count: ' + name)
        items.append((name, r['action'], path))
    return items


def main():
    import torch
    items = recordings()
    evaluate(items, OUT)
    if selected() != 'joint4':
        raise ValueError('These measurements describe the four-feature model.')
    model = load_model('joint4')
    summary = []
    windows = []
    for name, action, path in items:
        with np.load(path, allow_pickle=False) as data:
            coords = process(data['xyz'])
        x = design(coords, 'joint4')
        with torch.no_grad():
            probs = model(torch.from_numpy(x)).softmax(1).numpy()
            labels = probs.argmax(1)
        for i, (pred, values) in enumerate(zip(labels, x)):
            knee, elbow, gap, tilt = values * [180, 180, 2, 180]
            windows.append(dict(video=name, start=i*15, end_exclusive=i*15+30,
                                actual=action, prediction=CLASSES[pred],
                                top_score=round(float(probs[i,pred]), 6),
                                knee_range_deg=round(knee, 6), elbow_range_deg=round(elbow, 6),
                                ankle_range_ratio=round(gap, 6), tilt_deg=round(tilt, 6)))
        means = np.mean(x, axis=0) * [180, 180, 2, 180]
        summary.append(dict(video=name, windows=len(x),
                            correct_windows=int((labels == CLASSES.index(action)).sum()),
                            **{k: round(float(v), 4) for k, v in zip(
                                ('knee_range_deg','elbow_range_deg','ankle_range_ratio','tilt_deg'), means)}))
    save_rows(OUT / 'features.csv', summary)
    save_rows(OUT / 'windows.csv', windows)
    jack = []
    for view in ('front', 'side'):
        for pred in ('JumpingJack', 'BodyWeightSquats', 'PushUps'):
            group = [w for w in windows if w['video'] == 'JumpingJack_' + view and w['prediction'] == pred]
            if group:
                jack.append(dict(view=view, prediction=pred, count=len(group),
                                 knee_mean=round(np.mean([w['knee_range_deg'] for w in group]), 4),
                                 ankle_mean=round(np.mean([w['ankle_range_ratio'] for w in group]), 4)))
    save_rows(OUT / 'jack_windows.csv', jack)


if __name__ == '__main__':
    main()
