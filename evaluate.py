import argparse
from pathlib import Path

import numpy as np
import torch

from data import NAMES, loader, original_boxes, read_json, save_json
from model import ORiDT


def iou(box, others):
    others = np.asarray(others).reshape(-1, 4)
    lo = np.maximum(box[:2], others[:, :2])
    hi = np.minimum(box[2:], others[:, 2:])
    inter = np.maximum(hi-lo, 0).prod(1)
    area = np.maximum(box[2:]-box[:2], 0).prod()
    union = area + np.maximum(others[:, 2:]-others[:, :2], 0).prod(1) - inter
    return inter / np.maximum(union, 1e-12)


def ratio(a, b):
    return a / b if b else 0.0


def match(pred, gt, threshold, class_aware=True):
    # Confidence-ordered greedy matching; each reference can be used only once.
    taken, pairs = set(), []
    for p in sorted(range(len(pred)), key=lambda i: -pred[i]['score']):
        candidates = [j for j, g in enumerate(gt) if j not in taken and
                      (not class_aware or g['label'] == pred[p]['label'])]
        if not candidates:
            continue
        overlap = iou(np.array(pred[p]['box']), [gt[j]['box'] for j in candidates])
        j = int(overlap.argmax())
        if overlap[j] >= threshold:
            taken.add(candidates[j]); pairs.append((p, candidates[j], float(overlap[j])))
    return pairs


def average_precision(rows, label, threshold):
    scored = []
    support = 0
    for r in rows:
        gt = [g for g in r['ground_truth'] if g['label'] == label]
        pred = [p for p in r['predictions'] if p['label'] == label]
        support += len(gt)
        pairs = {p for p, _, _ in match(pred, gt, threshold)}
        scored.extend((p['score'], i in pairs) for i, p in enumerate(pred))
    if not support:
        return None
    if not scored:
        return 0.0
    scored.sort(key=lambda x: -x[0])
    tp = np.cumsum([v for _, v in scored], dtype=float)
    recall = tp / support
    precision = tp / np.arange(1, len(tp)+1)
    return float(np.mean([precision[recall >= r].max(initial=0) for r in np.linspace(0, 1, 101)]))


def label_metrics(cm):
    cm = np.asarray(cm)
    total = int(cm.sum())
    if not total:
        return None
    diag = cm.diagonal()
    p = np.divide(diag, cm.sum(0), out=np.zeros(6), where=cm.sum(0)>0)
    r = np.divide(diag, cm.sum(1), out=np.zeros(6), where=cm.sum(1)>0)
    f = np.divide(2*p*r, p+r, out=np.zeros(6), where=p+r>0)
    labels = np.arange(6)
    type_ok = labels[:, None]//3 == labels[None, :]//3
    diff = abs(labels[:, None]%3 - labels[None, :]%3)
    return dict(assignments=total, correct=int(diag.sum()), accuracy=float(diag.sum()/total),
                macro_precision=float(p.mean()), macro_recall=float(r.mean()), macro_f1=float(f.mean()),
                type_accuracy=float(cm[type_ok].sum()/total), stage_accuracy=float(cm[diff==0].sum()/total),
                ordinal_mae=float((cm*diff).sum()/total))


def evaluate_records(rows, confidence=.25, threshold=.5):
    counts = np.zeros((6, 3), dtype=np.int64)  # TP, FP, FN
    cm = np.zeros((6, 6), dtype=np.int64)
    matched, total_gt, total_pred = [], 0, 0
    for row in rows:
        gt = row['ground_truth']
        pred = [p for p in row['predictions'] if p['score'] >= confidence]
        total_gt += len(gt); total_pred += len(pred)
        pairs = match(pred, gt, threshold)
        counts[:, 1] += np.bincount([p['label'] for p in pred], minlength=6)
        counts[:, 2] += np.bincount([g['label'] for g in gt], minlength=6)
        for p, _, _ in pairs:
            c = pred[p]['label']
            counts[c] += [1, -1, -1]
        for p, j, overlap in match(pred, gt, threshold, class_aware=False):
            actual, predicted = gt[j]['label'], pred[p]['label']
            cm[actual, predicted] += 1
            matched.append(dict(image_id=row['image_id'], actual=actual, predicted=predicted,
                                iou=overlap, gt_box=gt[j]['box'], pred_box=pred[p]['box'],
                                scores=pred[p]['scores']))
    class_results = []
    for c in range(6):
        tp, fp, fn = map(int, counts[c])
        p, r = ratio(tp, tp+fp), ratio(tp, tp+fn)
        aps = [average_precision(rows, c, k/100) for k in range(50, 100, 5)]
        class_results.append(dict(label=NAMES[c], tp=tp, fp=fp, fn=fn, support=tp+fn,
                                  precision=p, recall=r, f1=ratio(2*p*r, p+r), ap50=aps[0],
                                  ap50_95=float(np.mean(aps)) if aps[0] is not None else None,
                                  ap_by_iou={str(k/100): v for k,v in zip(range(50,100,5), aps)}))
    mean = {}
    for key in ['precision', 'recall', 'f1', 'ap50', 'ap50_95']:
        vals = [r[key] for r in class_results if r[key] is not None and r['support'] > 0]
        mean[key] = float(np.mean(vals)) if vals else None
    return dict(confidence=confidence, iou=threshold, per_class=class_results, macro=mean,
                total_gt=total_gt, retained_predictions=total_pred, geometric_matches=len(matched),
                coverage=ratio(len(matched), total_gt), unmatched_gt=total_gt-len(matched),
                unmatched_predictions=total_pred-len(matched), confusion_matrix=cm.tolist(),
                assignments=label_metrics(cm)), matched


@torch.inference_mode()
def predict_records(model, batches, device, cfg):
    model.eval()
    rows = []
    for images, targets in batches:
        out = model(images.to(device))
        boxes = out['boxes'].cpu().numpy()
        scores = out['scores'].cpu().numpy()
        for i, target in enumerate(targets):
            r = target['record']
            b = original_boxes(boxes[i], target['meta'], cfg['image_size'])
            pred = []
            for box, s in zip(b, scores[i]):
                if np.any(box[2:] <= box[:2]):
                    continue
                c = int(s.argmax())
                pred.append(dict(box=box.tolist(), label=c, score=float(s[c]), scores=s.tolist()))
            rows.append(dict(image_id=r['id'], file=r['file'], predictions=pred,
                             ground_truth=[dict(box=box, label=c) for box,c in zip(r['boxes'], r['labels'])]))
    return rows


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = state['config']
    model = ORiDT(cfg, pretrained=False)
    model.load_state_dict(state['model'])
    return model.to(device).eval(), cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--manifest', default='data/prepared/manifest.json')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='runs/evaluation')
    p.add_argument('--split', default='test', choices=['train','val','test'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    model, cfg = load_model(a.checkpoint, a.device)
    records = read_json(a.manifest)['splits'][a.split]
    rows = predict_records(model, loader(a.root, records, cfg, workers=a.workers), a.device, cfg)
    result, matched = evaluate_records(rows, cfg['confidence'], cfg['iou'])
    out = Path(a.output)
    save_json(out/'predictions.json', rows)
    save_json(out/'matched.json', matched)
    save_json(out/'metrics.json', result)
    print(result['macro'])


if __name__ == '__main__':
    main()
