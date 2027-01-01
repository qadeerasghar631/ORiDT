import argparse
import time

import torch
from data import read_json, save_json
from model import ORiDT, attention_counts
from evaluate import load_model


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.json')
    p.add_argument('--checkpoint')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iterations', type=int, default=30)
    p.add_argument('--output', default='runs/profile.json')
    a = p.parse_args()
    if a.iterations < 1 or a.warmup < 0:
        p.error('Invalid iteration count')
    if a.checkpoint:
        model, cfg = load_model(a.checkpoint, a.device)
    else:
        cfg = read_json(a.config)
        model = ORiDT(cfg, pretrained=False).to(a.device).eval()
    x = torch.zeros(1,3,cfg['image_size'],cfg['image_size'], device=a.device)
    def sync():
        if a.device.startswith('cuda'):
            torch.cuda.synchronize(a.device)
    with torch.inference_mode():
        for _ in range(a.warmup):
            model(x)
        sync(); start = time.perf_counter()
        for _ in range(a.iterations):
            model(x); sync()
        elapsed = time.perf_counter()-start
        # PyTorch estimates FLOPs for supported operators only; fused attention may be omitted.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if a.device.startswith('cuda'):
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, with_flops=True) as prof:
            model(x); sync()
        flops = sum(e.flops or 0 for e in prof.key_averages())
    params = sum(v.numel() for v in model.parameters())
    trainable = sum(v.numel() for v in model.parameters() if v.requires_grad)
    result = dict(parameters=params, trainable=trainable, nontrainable=params-trainable,
                  parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),
                  attention=attention_counts(cfg), supported_operator_gflops=flops/1e9,
                  latency_ms=1000*elapsed/a.iterations, fps=a.iterations/elapsed,
                  device=a.device, gpu=torch.cuda.get_device_name(a.device) if a.device.startswith('cuda') else None,
                  torch=str(torch.__version__), input_shape=list(x.shape), iterations=a.iterations, warmup=a.warmup,
                  input='synthetic zero tensor', checkpoint=a.checkpoint,
                  scope='FP32 model forward only; excludes preprocessing and postprocessing; FLOPs cover supported operators only')
    save_json(a.output, result)
    print(result)
