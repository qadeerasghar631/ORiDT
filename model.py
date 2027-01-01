import math

import torch
from torch import nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights


def position(h, w, dim, device, dtype):
    # Separate sinusoidal coordinates for rows and columns.
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 4, device=device) / (dim // 4))
    y = torch.arange(h, device=device)[:, None] * freq
    x = torch.arange(w, device=device)[:, None] * freq
    y = torch.cat([y.sin(), y.cos()], -1)[:, None].expand(-1, w, -1)
    x = torch.cat([x.sin(), x.cos()], -1)[None].expand(h, -1, -1)
    return torch.cat([y, x], -1).reshape(1, h * w, dim).to(dtype)


class ORiDT(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        d = cfg['width']
        self.cfg = cfg
        self.levels = cfg['levels']
        self.head = cfg['head']
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        # The last MBConv stage has 256 channels; omit the 1280-channel classifier stem.
        self.backbone = efficientnet_v2_s(weights=weights).features[:7]
        self.projections = nn.ModuleDict({str(i): nn.Linear(c, d) for i, c in [(3, 64), (4, 160), (5, d)] if i in self.levels})
        self.deep_proj = nn.Linear(256, d) if d != 256 else nn.Identity()
        self.level_embed = nn.Parameter(torch.zeros(3, d))
        nn.init.normal_(self.level_embed, std=0.02)
        args = dict(d_model=d, nhead=cfg['heads'], dim_feedforward=cfg['ffn_width'],
                    dropout=cfg['dropout'], activation='gelu', batch_first=True, norm_first=False)
        self.encoder = (nn.TransformerEncoder(nn.TransformerEncoderLayer(**args), cfg['encoder_layers'])
                        if cfg['encoder_layers'] else nn.Identity())
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**args), cfg['decoder_layers'])
        self.queries = nn.Embedding(cfg['queries'], d)
        self.box = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))
        self.objectness = nn.Linear(d, 1)
        if self.head == 'joint':
            self.classifier = nn.Linear(d, 6)
        else:
            self.tomato_type = nn.Linear(d, 2)
            self.ripeness = nn.Linear(d, 2 if self.head == 'ordinal' else 3)

    def forward(self, x):
        features = {}
        for i, stage in enumerate(self.backbone):
            x = stage(x)
            if i in (3, 5, 6):
                features[{3: 3, 5: 4, 6: 5}[i]] = x
        deep = features[5]
        h, w = deep.shape[-2:]
        tokens = self.deep_proj(deep.flatten(2).transpose(1, 2))
        d = tokens.shape[-1]
        if self.cfg['encoder_layers']:
            tokens = self.encoder(tokens + position(h, w, d, tokens.device, tokens.dtype))
        memory = []
        for i in self.levels:
            f = features[i]
            h, w = f.shape[-2:]
            if i == 5:
                # F5 already has width d, even when the backbone width differs.
                v = self.projections['5'](tokens)
            else:
                v = self.projections[str(i)](f.flatten(2).transpose(1, 2))
            memory.append(v + position(h, w, d, v.device, v.dtype) + self.level_embed[i - 3])
        memory = torch.cat(memory, dim=1)
        z = self.decoder(self.queries.weight.unsqueeze(0).expand(x.shape[0], -1, -1), memory)
        out = {'boxes': self.box(z).sigmoid(), 'object_logits': self.objectness(z).squeeze(-1)}
        if self.head == 'joint':
            logits = self.classifier(z)
            out['class_logits'] = logits
            joint = logits.softmax(-1)
        else:
            t = self.tomato_type(z)
            s = self.ripeness(z)
            out['type_logits'] = t
            if self.head == 'ordinal':
                q0 = s[..., 0].sigmoid()
                q1 = q0 * s[..., 1].sigmoid()
                out['cumulative'] = torch.stack([q0, q1], -1)
                stage = torch.stack([1 - q0, q0 - q1, q1], -1)
            else:
                out['stage_logits'] = s
                stage = s.softmax(-1)
            joint = (t.softmax(-1).unsqueeze(-1) * stage.unsqueeze(-2)).flatten(-2)
        out['scores'] = out['object_logits'].sigmoid().unsqueeze(-1) * joint
        return out


def attention_counts(cfg):
    # Counts of score matrix entries, not FLOPs or allocated memory.
    size = cfg['image_size']
    grids = {i: math.ceil(size / (2 ** i)) ** 2 for i in (3, 4, 5)}
    q, h = cfg['queries'], cfg['heads']
    enc = cfg['encoder_layers'] * h * grids[5] ** 2
    self_attn = cfg['decoder_layers'] * h * q ** 2
    cross = cfg['decoder_layers'] * h * q * sum(grids[i] for i in cfg['levels'])
    return dict(encoder=enc, decoder_self=self_attn, decoder_cross=cross, total=enc + self_attn + cross)
