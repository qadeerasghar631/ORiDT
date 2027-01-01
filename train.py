import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data import loader, read_json, save_json
from evaluate import predict_records, evaluate_records
from loss import detection_loss
from model import ORiDT


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def epoch_loss(model, batches, cfg, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0., 0
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            out = model(images.to(device))
            loss = detection_loss(out, targets, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                optimizer.step()
            total += loss.item()*len(images); n += len(images)
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--manifest', default='data/prepared/manifest.json')
    p.add_argument('--config', default='config.json')
    p.add_argument('--output', default='runs/ordit')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--skip-train-ap', action='store_true', help='Skip the separate unaugmented training evaluation')
    a = p.parse_args()
    cfg = read_json(a.config)
    cfg['pretrained'] = cfg['pretrained'] and not a.no_pretrained
    seed_everything(cfg['seed'])
    splits = read_json(a.manifest)['splits']
    if any(not splits[k] for k in ['train','val','test']):
        raise ValueError('All three partitions must be nonempty.')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'best.pt').exists() or (out/'history.json').exists():
        raise FileExistsError('Choose a fresh output directory for this run.')
    save_json(out/'config.json', cfg)
    save_json(out/'splits.json', {k:[r['id'] for r in v] for k,v in splits.items()})
    save_json(out/'environment.json', dict(torch=str(torch.__version__), cuda=torch.version.cuda,
              device=a.device, gpu=torch.cuda.get_device_name(a.device) if a.device.startswith('cuda') else None))
    train = loader(a.root, splits['train'], cfg, True, a.workers)
    val = loader(a.root, splits['val'], cfg, workers=a.workers)
    train_eval = loader(a.root, splits['train'], cfg, workers=a.workers)
    model = ORiDT(cfg, pretrained=cfg['pretrained']).to(a.device)
    optim = AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    sched = CosineAnnealingLR(optim, T_max=cfg['epochs'])
    best, stale, history = float('inf'), 0, []
    start = time.perf_counter()
    for epoch in range(1, cfg['epochs']+1):
        tl = epoch_loss(model, train, cfg, a.device, optim)
        vl = epoch_loss(model, val, cfg, a.device)
        val_rows = predict_records(model, val, a.device, cfg)
        val_metrics, _ = evaluate_records(val_rows, cfg['confidence'], cfg['iou'])
        train_ap = None
        if not a.skip_train_ap:
            tm, _ = evaluate_records(predict_records(model, train_eval, a.device, cfg), cfg['confidence'], cfg['iou'])
            train_ap = tm['macro']['ap50']
        entry = dict(epoch=epoch, train_loss=tl, val_loss=vl, train_map50=train_ap,
                     val_map50=val_metrics['macro']['ap50'], lr=optim.param_groups[0]['lr'])
        history.append(entry)
        save_json(out/'history.json', history)
        if best-vl > cfg['min_delta']:
            best, stale = vl, 0
            torch.save(dict(model=model.state_dict(), config=cfg, epoch=epoch, val_loss=vl), out/'best.pt')
        else:
            stale += 1
        sched.step()
        print(f'Epoch {epoch:03d} | train {tl:.4f} | val {vl:.4f} | val AP50 {entry["val_map50"]}')
        if stale >= cfg['patience']:
            break
    state = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'])
    save_json(out/'run.json', dict(best_epoch=state['epoch'], stop_epoch=history[-1]['epoch'],
              training_seconds=time.perf_counter()-start))
    test = loader(a.root, splits['test'], cfg, workers=a.workers)
    rows = predict_records(model, test, a.device, cfg)
    metrics, matched = evaluate_records(rows, cfg['confidence'], cfg['iou'])
    save_json(out/'predictions.json', rows)
    save_json(out/'matched.json', matched)
    save_json(out/'metrics.json', metrics)


if __name__ == '__main__':
    main()
