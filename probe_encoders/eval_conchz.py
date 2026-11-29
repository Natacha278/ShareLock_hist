#!/usr/bin/env python
"""
Zero-shot patch classification (BACH, CRC-VAL-HE-7K, MHIST, BreakHis, BRACS) and ARCH retrieval
with CONCH-Z (MahmoodLab/CONCH-Z, LIMIT, NeurIPS 2026): the CONCH v1.5 ViT-L/16 vision tower
(unchanged) + proj_contrast + a LIMIT-trained text tower, 448x448 input, 768-d shared space.
Protocol, prompts and metrics come from zeroshot_common.py (identical to eval_conch.py).

--model: local snapshot (huggingface-cli download MahmoodLab/CONCH-Z --local-dir ...) or the hub id.

Example:
  python eval_conchz.py --model /project/.../weights/CONCH-Z --out-dir /project/.../zeroshot_vlm_eval \
      --bach-root $L/bach --crc-root $L/crc7k --mhist-root $L/mhist \
      --breakhis-root $L/breakhis --bracs-root $L/bracs \
      --arch pubmed=$L/arch_pubmed --arch books=$L/arch_books
"""
import sys
from pathlib import Path

import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # zeroshot_common.py sits next to this file
import zeroshot_common                                       # noqa: E402


class ConchZ:
    name = "conchz"
    default = "MahmoodLab/CONCH-Z"

    def __init__(self, path, device):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(path, trust_remote_code=True).eval().to(device)
        self.device, self.eval_transform = device, self.m.eval_transform

    def image_features(self, x):
        """Pooled CONCH v1.5 feature (= Trident conch_v15), before proj_contrast."""
        return self.m.encode_image_features(x)

    def project(self, f):
        if hasattr(self.m, "project_image_features"):
            return self.m.project_image_features(f)
        return F.normalize(f @ self.m.visual.proj_contrast, dim=-1)

    def text(self, texts):
        return self.m.encode_text(self.m.tokenizer(list(texts)).to(self.device), normalize=True)


if __name__ == "__main__":
    zeroshot_common.main(ConchZ, description=__doc__)