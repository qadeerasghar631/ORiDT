import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import roc_curve, auc, f1_score
from sklearn.model_selection import StratifiedKFold

from data import NAMES, letterbox, normalize, original_boxes, read_json, save_json
from evaluate import load_model


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()


def plots(run, out):
    out.mkdir(parents=True, exist_ok=True)
    metrics = read_json(run/'metrics.json')
    cm = np.asarray(metrics['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues')
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j] > cm.max()/2 else 'black')
    ax.set_xticks(range(6), NAMES, rotation=30, ha='right'); ax.set_yticks(range(6), NAMES)
    ax.set(xlabel='Predicted label', ylabel='Reference label', title='Class-agnostic matched assignments')
    fig.colorbar(im, ax=ax); save_plot(out/'confusion_matrix.png')
    classes = metrics['per_class']
    x = np.arange(6)
    plt.figure(figsize=(9, 4))
    for j, key in enumerate(['precision','recall','f1']):
        plt.bar(x+(j-1)*.25, [100*r[key] for r in classes], .25, label=key)
    plt.xticks(x, NAMES, rotation=25, ha='right'); plt.ylabel('Percent'); plt.legend(); save_plot(out/'detection_metrics.png')
    plt.figure(figsize=(9, 4))
    for j, key in enumerate(['ap50','ap50_95']):
        plt.bar(x+(j-.5)*.35, [100*r[key] if r[key] is not None else np.nan for r in classes], .35, label=key)
    plt.xticks(x, NAMES, rotation=25, ha='right'); plt.ylabel('AP (%)'); plt.legend(); save_plot(out/'average_precision.png')
    if (run/'history.json').exists():
        hist = read_json(run/'history.json')
        epochs = [r['epoch'] for r in hist]
        for keys, name in [(['train_loss','val_loss'], 'loss'), (['train_map50','val_map50'], 'map50')]:
            plt.figure(figsize=(7, 4))
            for k in keys:
                if any(r[k] is not None for r in hist):
                    plt.plot(epochs, [r[k] if r[k] is not None else np.nan for r in hist], label=k)
            if (run/'run.json').exists():
                best = read_json(run/'run.json')['best_epoch']
                plt.axvline(best, ls='--', label='Selected checkpoint')
            plt.xlabel('Epoch'); plt.ylabel(name); plt.legend(); save_plot(out/(name+'.png'))
    matches = read_json(run/'matched.json')
    if not matches:
        return
    y = np.array([r['actual'] for r in matches]); pred = np.array([r['predicted'] for r in matches])
    scores = np.array([r['scores'] for r in matches])
    plt.figure(figsize=(7, 5)); areas = {}
    for i, name in enumerate(NAMES):
        binary = y == i
        if binary.all() or not binary.any():
            continue
        fpr, tpr, _ = roc_curve(binary, scores[:,i]); areas[name] = float(auc(fpr,tpr))
        plt.plot(fpr, tpr, label=f'{name} ({areas[name]:.4f})')
    plt.plot([0,1],[0,1], '--', color='grey'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
    plt.legend(fontsize=8); save_plot(out/'roc_matched.png')
    save_json(out/'auc.json', {'classes':areas, 'macro_auc':float(np.mean(list(areas.values()))) if areas else None,
                              'population':'IoU-matched retained predictions only'})
    if np.bincount(y, minlength=6).min() >= 5:
        subsets = []
        for _, idx in StratifiedKFold(5, shuffle=True, random_state=42).split(scores, y):
            subsets.append(dict(n=len(idx), accuracy=float((y[idx]==pred[idx]).mean()),
                                macro_f1=float(f1_score(y[idx], pred[idx], labels=range(6), average='macro', zero_division=0))))
        save_json(out/'subsets.json', {'subsets':subsets, 'note':'Descriptive subsets of one evaluation, not cross-validation',
                  'mean':{k:float(np.mean([r[k] for r in subsets])) for k in ['accuracy','macro_f1']},
                  'sample_sd':{k:float(np.std([r[k] for r in subsets], ddof=1)) for k in ['accuracy','macro_f1']}})


def draw_image(image, model, cfg, device, output, cam=False, query=None):
    canvas, _, meta = letterbox(np.asarray(image), [], cfg['image_size'])
    x = normalize(canvas).unsqueeze(0).to(device)
    activation = []
    hook = None
    if cam:
        # C5 is the last retained spatial backbone stage, before the Transformer.
        hook = model.backbone[6].register_forward_hook(lambda m, inp, v: activation.append(v))
    try:
        if cam:
            with torch.enable_grad():
                output_tensor = model(x)
                scores = output_tensor['scores'][0]
                best_score, best_class = scores.max(-1)
                q = int(best_score.argmax()) if query is None else query
                if not 0 <= q < len(scores):
                    raise ValueError('Query index out of range')
                if float(best_score[q].detach()) < cfg['confidence']:
                    raise ValueError('Selected query is below the confidence threshold.')
                grad = torch.autograd.grad(scores[q, best_class[q]], activation[0])[0]
                heat = (grad.mean((2,3), keepdim=True)*activation[0]).sum(1).relu()[0]
                heat = heat.detach().cpu().numpy()
                heat -= heat.min(); heat /= max(heat.max(), 1e-12)
                n = cfg['image_size']
                heat = cv2.resize(heat, (n,n), interpolation=cv2.INTER_LINEAR)
                rx, ry, px, py, w, h = meta
                heat = cv2.resize(heat[py:py+round(h*ry), px:px+round(w*rx)], (w,h), interpolation=cv2.INTER_LINEAR)
                colored = cv2.cvtColor(cv2.applyColorMap((heat*255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
                overlay = cv2.addWeighted(np.asarray(image), .6, colored, .4, 0)
                Image.fromarray(overlay).save(output/'gradcam.png')
                save_json(output/'gradcam.json', dict(layer='backbone.6', query=q, class_id=int(best_class[q]),
                          score=float(best_score[q].detach()), opacity=.4, target='objectness times joint class probability'))
        else:
            with torch.inference_mode():
                output_tensor = model(x)
    finally:
        if hook is not None:
            hook.remove()
    scores = output_tensor['scores'][0].detach().cpu().numpy()
    boxes = original_boxes(output_tensor['boxes'][0].detach().cpu().numpy(), meta, cfg['image_size'])
    image = image.copy(); draw = ImageDraw.Draw(image)
    colors = ['#309e39','#f3b020','#db3636','#20ba9a','#f7c948','#e94580']
    detections = []
    for q, (box, s) in enumerate(zip(boxes, scores)):
        c = int(s.argmax()); score = float(s[c])
        if score < cfg['confidence'] or np.any(box[2:] <= box[:2]):
            continue
        draw.rectangle(tuple(box), outline=colors[c], width=max(2,image.width//250))
        draw.text((box[0]+2, max(0,box[1]-14)), f'{NAMES[c]} {score:.2%}', fill=colors[c], stroke_width=1, stroke_fill='black')
        detections.append(dict(query=q, box=box.tolist(), label=NAMES[c], score=score))
    image.save(output/'detections.png')
    save_json(output/'detections.json', detections)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', help='Directory containing evaluation JSON and optional history')
    p.add_argument('--checkpoint')
    p.add_argument('--image')
    p.add_argument('--gradcam', action='store_true')
    p.add_argument('--query', type=int)
    p.add_argument('--output', default='runs/figures')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if a.run:
        plots(Path(a.run), out)
    if a.image:
        if not a.checkpoint:
            p.error('--image requires --checkpoint')
        model, cfg = load_model(a.checkpoint, a.device)
        with Image.open(a.image) as im:
            draw_image(im.convert('RGB'), model, cfg, a.device, out, a.gradcam, a.query)
    if not a.run and not a.image:
        p.error('Provide --run or --image')
