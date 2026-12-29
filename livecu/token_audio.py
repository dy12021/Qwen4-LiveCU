"""Project a local CTC lattice onto Qwen4 wordpieces for ASR-assisted listening.

The old free mode maps each CTC emission independently. A Mandarin word such
as 查找 is then broken into separate tokens, even when its acoustic posterior
is almost certain. Re-segment the surviving hypotheses with the actual local
Qwen tokenizer. Mix acoustic alternatives only if the token boundaries agree.
No training, prototype substitution, UI metadata or remote model is involved.
"""
from functools import lru_cache
import math
import sys

import numpy as np


class Wordpieces:
    def __init__(self):
        from .engine import config, local
        from strata_tokenizer import Tokenizer
        source = str(local / 'Strata/install/third_party/llama.cpp/gguf-py')
        if source not in sys.path:
            sys.path.insert(0, source)
        import gguf
        path = config()['args'][3]
        self.tok = Tokenizer.from_gguf(path)
        self.gg = gguf.GGUFReader(path)
        self.tensor = next(t for t in self.gg.tensors if t.name == 'token_embd.weight')
        self.dequantize = gguf.quants.dequantize
        self._row = lru_cache(maxsize=2048)(self._unpack)

    def _unpack(self, idx):
        w = self.tensor
        return self.dequantize(w.data[idx:idx + 1], w.tensor_type)[0].astype('f4')

    def encode(self, text):
        return tuple(self.tok.encode(text, parse_special=False))

    def project(self, lattice):
        pieces = [s for s, _ in lattice]
        top = self.encode(''.join(pieces).strip())
        if not 1 <= len(top) <= 80:
            return None, 0
        candidates = [{token: 1.} for token in top]
        # Limit alternatives to plausible acoustic confusions. If tokenization
        # shifts left or right, retain the stable hypothesis at that boundary.
        alternatives = sorted((cost, i, label) for i, (s, choices) in enumerate(lattice)
                              for label, cost in choices[:3]
                              if cost < 5.5 and len(label) == len(s) and label.strip())
        count = 0
        for cost, i, label in alternatives[:16]:
            alt = pieces[:i] + [label] + pieces[i + 1:]
            ids = self.encode(''.join(alt).strip())
            if len(ids) != len(top):
                continue
            changed = [j for j, (a, b) in enumerate(zip(top, ids)) if a != b]
            if len(changed) != 1:
                continue
            k = changed[0]
            if len(self.tok.decode([ids[k]])) != len(self.tok.decode([top[k]])):
                continue
            candidates[k][ids[k]] = math.exp(-cost)
            count += 1
        all_ids = list(dict.fromkeys(j for bag in candidates for j in bag))
        rows = {j: self._row(int(j)) for j in all_ids}
        values = [sum(rows[j] * w for j, w in bag.items()) / sum(bag.values()) for bag in candidates]
        return np.asarray(values, dtype='f4'), count
