import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, generalized_box_iou


def detection_loss(out, targets, cfg):
    obj = out['object_logits']
    object_targets = torch.zeros_like(obj)
    boxes, refs, labels, rows = [], [], [], []
    for i, target in enumerate(targets):
        b = target['boxes'].to(obj.device)
        c = target['labels'].to(obj.device)
        if not len(c):
            continue
        if len(c) > obj.shape[1]:
            raise ValueError('More objects than queries; increase queries or reduce augmentation density.')
        with torch.no_grad():
            pred = out['boxes'][i]
            l1 = torch.cdist(pred, b, p=1)
            giou = generalized_box_iou(box_convert(pred, 'cxcywh', 'xyxy'), box_convert(b, 'cxcywh', 'xyxy'))
            a, g, k = cfg['match_weights']
            cost = a * l1 + g * (1 - giou) - k * out['scores'][i][:, c].clamp_min(1e-8).log()
            p, r = linear_sum_assignment(cost.cpu().numpy())
            p = torch.as_tensor(p, device=obj.device)
            r = torch.as_tensor(r, device=obj.device)
        object_targets[i, p] = 1
        boxes.append(out['boxes'][i, p]); refs.append(b[r]); labels.append(c[r])
        rows.append((i, p))
    object_loss = F.binary_cross_entropy_with_logits(obj, object_targets)
    zero = obj.sum() * 0
    l1 = giou = type_loss = stage_loss = zero
    if rows:
        b, ref, c = torch.cat(boxes), torch.cat(refs), torch.cat(labels)
        l1 = F.l1_loss(b, ref, reduction='sum') / len(c)
        giou = 1 - generalized_box_iou(box_convert(b, 'cxcywh', 'xyxy'), box_convert(ref, 'cxcywh', 'xyxy')).diag().mean()
        def matched(key):
            return torch.cat([out[key][i, p] for i, p in rows])
        if cfg['head'] == 'joint':
            type_loss = F.cross_entropy(matched('class_logits'), c)
        else:
            type_loss = F.cross_entropy(matched('type_logits'), c // 3)
            stage = c % 3
            if cfg['head'] == 'ordinal':
                y = torch.stack([stage > 0, stage > 1], -1).float()
                stage_loss = F.binary_cross_entropy(matched('cumulative').clamp(1e-7, 1-1e-7), y)
            else:
                stage_loss = F.cross_entropy(matched('stage_logits'), stage)
    return sum(w * v for w, v in zip(cfg['loss_weights'], [object_loss, l1, giou, type_loss, stage_loss]))
