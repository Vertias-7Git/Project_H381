# -*- coding: utf-8 -*-
"""Extra artifact-security tests for the exact formats used by the prototype:
object-array .npz datasets and torch checkpoints.
"""
import os, sys, json, hashlib, hmac
import numpy as np
import torch

OUT = '../results/artifact_extra.json'


class Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f'echo H381-ARTIFACT-RCE > "{self.marker}"',))


def run(tmp):
    os.makedirs(tmp, exist_ok=True)
    marker = os.path.join(tmp, 'pwned.txt')
    res = {}

    # ---- 1. object-array npz (dataset format) ----
    if os.path.exists(marker):
        os.remove(marker)
    npz = os.path.join(tmp, 'evil_dataset.npz')
    np.savez(npz, x=np.array([Payload(marker)], dtype=object))
    with np.load(npz, allow_pickle=True) as z:
        _ = z['x']
    res['npz_allow_pickle_rce'] = os.path.exists(marker)
    try:
        with np.load(npz, allow_pickle=False) as z:
            _ = z['x']
        res['npz_allow_pickle_false_blocked'] = False
    except ValueError:
        res['npz_allow_pickle_false_blocked'] = True

    # ---- 2. torch checkpoint (model format) ----
    if os.path.exists(marker):
        os.remove(marker)
    pt = os.path.join(tmp, 'evil_model.pt')
    torch.save({'state': Payload(marker)}, pt)
    try:
        torch.load(pt, weights_only=False)
        res['torch_weights_only_false_rce'] = os.path.exists(marker)
    except Exception:
        res['torch_weights_only_false_rce'] = False
    try:
        torch.load(pt, weights_only=True)
        res['torch_weights_only_true_blocked'] = False
    except Exception:
        res['torch_weights_only_true_blocked'] = True

    # ---- 3. HMAC manifest for the npz blob ----
    key = b'h381-demo-key'
    blob = open(npz, 'rb').read()
    mac = hmac.new(key, blob, hashlib.sha256).hexdigest()
    res['hmac_rejects_tamper'] = not hmac.compare_digest(
        mac, hmac.new(key, blob + b'x', hashlib.sha256).hexdigest())
    return res


if __name__ == '__main__':
    r = run(os.path.join('..', 'models', '_artifact_demo2'))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
