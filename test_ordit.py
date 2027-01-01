import copy
import json

import numpy as np
import torch
from PIL import Image

from data import letterbox, original_boxes, prepare, TomatoDataset
from evaluate import evaluate_records
from loss import detection_loss
from model import ORiDT, attention_counts


CFG = json.load(open('config.json'))


def test_attention_counts():
    assert attention_counts(CFG) == dict(encoder=3840000, decoder_self=240000,
                                         decoder_cross=20160000, total=24240000)


def test_letterbox_roundtrip():
    image = np.zeros((51, 103, 3), dtype=np.uint8)
    b = np.array([[10, 5, 90, 45]], dtype=np.float32)
    canvas, xy, meta = letterbox(image, b, 640)
    center = np.concatenate([(xy[:,:2]+xy[:,2:])/2, xy[:,2:]-xy[:,:2]], 1)/640
    assert canvas.shape == (640,640,3)
    np.testing.assert_allclose(original_boxes(center, meta, 640), b, atol=1e-4)


def test_evaluator():
    # Small synthetic fixture: two localized objects, one wrong class and one duplicate.
    p = lambda box, c, s: dict(box=box, label=c, score=s, scores=[s if j==c else 0.01 for j in range(6)])
    rows = [dict(image_id='test', ground_truth=[dict(box=[0,0,10,10],label=0),dict(box=[20,20,30,30],label=1)],
                 predictions=[p([0,0,10,10],0,.9),p([0,0,10,10],0,.8),p([20,20,30,30],2,.7)])]
    result, matched = evaluate_records(rows)
    assert result['per_class'][0]['tp'] == 1
    assert result['per_class'][0]['fp'] == 1
    assert result['per_class'][1]['fn'] == 1
    assert result['geometric_matches'] == 2 and result['unmatched_predictions'] == 1
    assert result['assignments']['ordinal_mae'] == .5
    assert result['per_class'][0]['ap50'] == 1.0
    assert result['per_class'][1]['ap50'] == 0.0
    assert len(matched) == 2
    empty, _ = evaluate_records([dict(image_id='empty', ground_truth=[], predictions=[])])
    assert empty['assignments'] is None


def test_manifest(tmp_path):
    images = tmp_path/'images'; images.mkdir()
    coco = dict(images=[], annotations=[], categories=[dict(id=11,name='b_green')])
    for i in range(7):
        name = f'{i}.png'
        Image.new('RGB',(32,48),(i*20,0,0)).save(images/name)
        coco['images'].append(dict(id=i,file_name=name,width=32,height=48))
        coco['annotations'].append(dict(id=i,image_id=i,category_id=11,bbox=[2,3,10,12]))
    (tmp_path/'coco.json').write_text(json.dumps(coco))
    output = tmp_path/'prepared'
    prepare(tmp_path, [('coco.json','images')], output)
    splits = json.loads((output/'manifest.json').read_text())['splits']
    assert [len(splits[k]) for k in ['train','val','test']] == [5,1,1]
    cfg = dict(CFG,image_size=64)
    x, y = TomatoDataset(tmp_path,splits['test'],cfg)[0]
    assert x.shape == (3,64,64) and y['labels'].tolist() == [0]
    train = TomatoDataset(tmp_path,splits['train'],dict(cfg,mosaic=1.),training=True)
    x, y = train[0]
    assert x.shape == (3,64,64) and (y['boxes']>=0).all() and (y['boxes']<=1).all()


def test_model_and_loss():
    torch.set_num_threads(2)
    cfg = dict(CFG, image_size=64, width=64, ffn_width=128, encoder_layers=1, decoder_layers=1, queries=8)
    targets = [dict(boxes=torch.tensor([[.5,.5,.2,.2]]), labels=torch.tensor([1]))]
    for head in ['ordinal','joint','nominal']:
        c = dict(cfg, head=head)
        net = ORiDT(c).eval()
        with torch.no_grad():
            out = net(torch.zeros(1,3,64,64))
            assert out['boxes'].shape == (1,8,4)
            assert out['scores'].shape == (1,8,6)
            assert torch.allclose(out['scores'].sum(-1), out['object_logits'].sigmoid(), atol=1e-6)
            if head == 'ordinal':
                assert (out['cumulative'][...,0] >= out['cumulative'][...,1]).all()
            assert torch.isfinite(detection_loss(out, targets, c))
            assert torch.isfinite(detection_loss(out, [dict(boxes=torch.empty(0,4), labels=torch.empty(0,dtype=torch.long))], c))
