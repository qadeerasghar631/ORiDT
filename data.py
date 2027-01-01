import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

NAMES = ['Normal Green', 'Normal Half-ripe', 'Normal Fully Ripe',
         'Cherry Green', 'Cherry Half-ripe', 'Cherry Fully Ripe']
CATEGORIES = ['b_green', 'b_half_ripened', 'b_fully_ripened',
              'l_green', 'l_half_ripened', 'l_fully_ripened']
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def clip_boxes(boxes, labels, w, h):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    labels = np.asarray(labels, dtype=np.int64)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    keep = np.isfinite(boxes).all(1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep], labels[keep]


def load_coco(root, annotation, image_dir, source):
    coco = read_json(root / annotation)
    names = {c['id']: CATEGORIES.index(c['name']) for c in coco['categories']}
    records = {}
    for image in coco['images']:
        key = image['id']
        if key in records:
            raise ValueError(f'Duplicate image ID: {key}')
        path = root / image_dir / image['file_name']
        with Image.open(path) as im:
            w, h = im.size
        if (w, h) != (image['width'], image['height']):
            raise ValueError(f'COCO dimensions do not match {path}')
        records[key] = dict(id=f'{source}/{key}', file=str(path.resolve().relative_to(root.resolve())),
                            width=w, height=h, boxes=[], labels=[])
    for a in coco['annotations']:
        if a.get('iscrowd', 0):
            raise ValueError('Crowd annotation found; this evaluator expects ordinary instance boxes.')
        r = records[a['image_id']]
        x, y, w, h = a['bbox']
        if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
            continue
        r['boxes'].append([x, y, x+w, y+h])
        r['labels'].append(names[a['category_id']])
    for r in records.values():
        b, c = clip_boxes(r['boxes'], r['labels'], r['width'], r['height'])
        r['boxes'], r['labels'] = b.tolist(), c.tolist()
        r['sha256'] = hashlib.sha256((root / r['file']).read_bytes()).hexdigest()
    return list(records.values())


def prepare(root, sources, output, seed=42, split_file=None):
    root, output = Path(root), Path(output)
    records = []
    for i, (annotation, images) in enumerate(sources):
        records += load_coco(root, annotation, images, f'source{i}')
    records.sort(key=lambda r: r['id'])
    if len({r['file'] for r in records}) != len(records):
        raise ValueError('The same image path was listed more than once.')
    lookup = {r['id']: r for r in records}
    if split_file:
        ids = read_json(split_file)
    else:
        keys = list(lookup)
        random.Random(seed).shuffle(keys)
        n = round(len(keys) * .15)
        ids = {'train': keys[2*n:], 'val': keys[n:2*n], 'test': keys[:n]}
    if set(ids) != {'train', 'val', 'test'}:
        raise ValueError('Expected train, val and test split keys.')
    flat = sum(ids.values(), [])
    if len(flat) != len(set(flat)) or set(flat) != set(lookup):
        raise ValueError('Split IDs must partition all images exactly once.')
    splits = {k: [lookup[i] for i in v] for k, v in ids.items()}
    hashes = {k: {r['sha256'] for r in v} for k, v in splits.items()}
    if hashes['train'] & hashes['val'] or hashes['train'] & hashes['test'] or hashes['val'] & hashes['test']:
        raise ValueError('Identical image files cross partitions. Supply a grouped split manifest.')
    summary = {}
    for name, rows in splits.items():
        counts = np.bincount(np.array([c for r in rows for c in r['labels']], dtype=int), minlength=6)
        summary[name] = dict(images=len(rows), annotations=int(counts.sum()), classes=counts.tolist())
        for r in rows:
            target = output / 'labels' / name / (r['id'].replace('/', '_') + '.txt')
            target.parent.mkdir(parents=True, exist_ok=True)
            b = np.asarray(r['boxes']).reshape(-1, 4)
            b = np.concatenate([(b[:, :2] + b[:, 2:])/2, b[:, 2:] - b[:, :2]], 1)
            b /= [r['width'], r['height'], r['width'], r['height']]
            target.write_text(''.join(f'{c} ' + ' '.join(f'{x:.8f}' for x in box) + '\n' for c, box in zip(r['labels'], b)))
    save_json(output / 'splits.json', ids)
    save_json(output / 'manifest.json', {'splits': splits, 'summary': summary,
              'seed': seed, 'partition': 'provided identifiers' if split_file else 'seeded image-level split'})
    print(json.dumps(summary, indent=2))


def letterbox(image, boxes, size):
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    px, py = (size - nw)//2, (size - nh)//2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[py:py+nh, px:px+nw] = cv2.resize(image, (nw, nh))
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes = boxes * np.array([nw/w, nh/h, nw/w, nh/h], np.float32) + [px, py, px, py]
    return canvas, boxes.astype(np.float32), (nw/w, nh/h, px, py, w, h)


def original_boxes(boxes, meta, size):
    # Convert normalized center boxes to source-image corners.
    boxes = np.asarray(boxes).reshape(-1, 4) * size
    xy = np.concatenate([boxes[:, :2]-boxes[:, 2:]/2, boxes[:, :2]+boxes[:, 2:]/2], 1)
    rx, ry, px, py, w, h = meta
    xy = (xy - [px, py, px, py]) / [rx, ry, rx, ry]
    xy[:, [0, 2]] = xy[:, [0, 2]].clip(0, w)
    xy[:, [1, 3]] = xy[:, [1, 3]].clip(0, h)
    return xy


def normalize(image):
    x = (image.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class TomatoDataset(Dataset):
    def __init__(self, root, records, cfg, training=False):
        self.root, self.records, self.cfg, self.training = Path(root), records, cfg, training
        self.size = cfg['image_size']

    def __len__(self):
        return len(self.records)

    def read(self, idx):
        r = self.records[idx]
        with Image.open(self.root / r['file']) as image:
            image = np.asarray(image.convert('RGB'))
        return image, np.asarray(r['boxes'], dtype=np.float32).reshape(-1, 4), np.asarray(r['labels'], dtype=np.int64)

    def mosaic(self, idx):
        half = self.size // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        boxes, labels = [], []
        for k, j in enumerate([idx] + random.choices(range(len(self)), k=3)):
            im, b, c = self.read(j)
            im, b, _ = letterbox(im, b, half)
            x, y = (k % 2)*half, (k // 2)*half
            canvas[y:y+half, x:x+half] = im
            boxes.append(b + [x, y, x, y]); labels.append(c)
        return canvas, np.concatenate(boxes), np.concatenate(labels)

    def augment(self, im, b, c):
        n = self.size
        cfg = self.cfg
        scale = random.uniform(*cfg['scale'])
        mat = cv2.getRotationMatrix2D((n/2, n/2), 0, scale)
        im = cv2.warpAffine(im, mat, (n, n), borderValue=(114, 114, 114))
        b = b * scale + [mat[0, 2], mat[1, 2], mat[0, 2], mat[1, 2]]
        if random.random() < cfg['hflip']:
            im = im[:, ::-1].copy()
            b[:, [0, 2]] = n - b[:, [2, 0]]
        if random.random() < cfg['vflip']:
            im = im[::-1].copy()
            b[:, [1, 3]] = n - b[:, [3, 1]]
        if random.random() < cfg['blur']:
            kernel = np.zeros((5, 5), np.float32); kernel[2] = .2
            if random.random() < .5:
                kernel = kernel.T.copy()
            im = cv2.filter2D(im, -1, kernel)
        if random.random() < cfg['noise']:
            im = np.clip(im.astype(np.float32) + np.random.normal(0, 5, im.shape), 0, 255).astype(np.uint8)
        delta = cfg['brightness_contrast']
        im = np.clip(im.astype(np.float32) * random.uniform(1-delta, 1+delta) + 255*random.uniform(-delta, delta), 0, 255).astype(np.uint8)
        b, c = clip_boxes(b, c, n, n)
        return im, b, c

    def __getitem__(self, idx):
        r = self.records[idx]
        im, b, c = self.read(idx)
        im, b, meta = letterbox(im, b, self.size)
        if self.training:
            if random.random() < self.cfg['mosaic']:
                im, b, c = self.mosaic(idx)
            im, b, c = self.augment(im, b, c)
            # Do not discard annotations to fit the query budget. Use the original view if mosaic is too dense.
            if len(c) > self.cfg['queries']:
                im, b, c = self.read(idx)
                im, b, meta = letterbox(im, b, self.size)
                im, b, c = self.augment(im, b, c)
        b = np.concatenate([(b[:, :2]+b[:, 2:])/2, b[:, 2:]-b[:, :2]], 1) / self.size
        return normalize(im), {'boxes': torch.tensor(b, dtype=torch.float32), 'labels': torch.tensor(c, dtype=torch.long),
                               'record': r, 'meta': meta}


def collate(batch):
    x, y = zip(*batch)
    return torch.stack(x), list(y)


def loader(root, records, cfg, training=False, workers=2):
    return DataLoader(TomatoDataset(root, records, cfg, training), batch_size=cfg['batch_size'],
                      shuffle=training, num_workers=workers, collate_fn=collate,
                      generator=torch.Generator().manual_seed(cfg['seed']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Prepare Laboro Tomato COCO annotations.')
    p.add_argument('--root', required=True)
    p.add_argument('--source', nargs=2, action='append', required=True, metavar=('COCO_JSON', 'IMAGE_DIR'))
    p.add_argument('--output', default='data/prepared')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split-file', help='Original train/val/test IDs, if available')
    a = p.parse_args()
    prepare(a.root, a.source, a.output, a.seed, a.split_file)
