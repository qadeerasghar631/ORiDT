import argparse
from pathlib import Path

from data import read_json, save_json
from model import attention_counts

# TE depth, feature levels, head, decoder depth (Table 17).
VARIANTS = {
    'A1': (0, [5], 'joint', 3), 'A2': (3, [5], 'joint', 3),
    'A3': (0, [3,4,5], 'joint', 3), 'A4': (0, [5], 'ordinal', 3),
    'A5': (3, [3,4,5], 'joint', 3), 'A6': (3, [5], 'ordinal', 3),
    'A7': (0, [3,4,5], 'ordinal', 3), 'A8': (3, [3,4,5], 'ordinal', 3),
    'A9': (3, [4,5], 'ordinal', 3), 'A10': (3, [3,5], 'ordinal', 3),
    'A11': (3, [3,4,5], 'ordinal', 2),
    'nominal_stage': (3, [3,4,5], 'nominal', 3),
}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.json')
    p.add_argument('--output', default='runs/ablations')
    a = p.parse_args(); base = read_json(a.config); root = Path(a.output)
    counts = {}
    for name, (enc, levels, head, dec) in VARIANTS.items():
        cfg = dict(base, encoder_layers=enc, levels=levels, head=head, decoder_layers=dec)
        save_json(root/(name+'.json'), cfg)
        counts[name] = attention_counts(cfg)
    save_json(root/'attention_counts.json', counts)
    print('Saved variant configurations and analytical attention counts to', root)
