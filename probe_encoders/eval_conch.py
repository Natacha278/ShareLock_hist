#!/usr/bin/env python
"""
Zero-shot patch classification (BACH, CRC-VAL-HE-7K, MHIST, BreakHis, BRACS) and ARCH retrieval
with CONCH v1 (MahmoodLab/conch, Lu et al., Nature Medicine 2024): CoCa ViT-B/16, 448x448 input,
512-d shared space. Protocol, prompts and metrics come from zeroshot_common.py (identical to
eval_conchz.py).

Needs the CONCH code:  pip install git+https://github.com/mahmoodlab/CONCH.git
--model: folder holding pytorch_model.bin (huggingface-cli download MahmoodLab/conch --local-dir ...),
the .bin itself, or hf_hub:MahmoodLab/conch (online only).

Example:
  python eval_conch.py --model /project/.../weights/conch --out-dir /project/.../zeroshot_vlm_eval \
      --bach-root $L/bach --crc-root $L/crc7k --mhist-root $L/mhist \
      --breakhis-root $L/breakhis --bracs-root $L/bracs \
      --arch pubmed=$L/arch_pubmed --arch books=$L/arch_books
"""
import sys
from pathlib import Path

import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # zeroshot_common.py sits next to this file
import zeroshot_common                                       # noqa: E402


class Conch:
    name = "conch"
    default = "hf_hub:MahmoodLab/conch"

    def __init__(self, path, device):
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
        if not path.startswith("hf_hub:") and Path(path).is_dir():
            path = str(Path(path) / "pytorch_model.bin")
        # preprocess = Resize(448, bicubic) + CenterCrop(448) + OpenAI-CLIP normalisation
        self.m, self.eval_transform = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=path,
                                                                   device=device)
        self.m.eval()
        self.device, self.tok = device, get_tokenizer()

    def image_features(self, x):
        """Attentional-pooled feature before proj_contrast (= encode_image(x, proj_contrast=False))."""
        return self.m.visual.forward_no_head(x, normalize=False)

    def project(self, f):
        """Together with image_features: identical to encode_image(x, proj_contrast=True, normalize=True)."""
        return F.normalize(f @ self.m.visual.proj_contrast, dim=-1)

    def tokenize(self, texts):
        """Same as conch.open_clip_custom.tokenize (127 tokens + a <pad> slot for <cls>), but through
        tokenizer(...) instead of batch_encode_plus, which transformers v5 removed."""
        ids = self.tok(list(texts), max_length=127, add_special_tokens=True, return_token_type_ids=False,
                       truncation=True, padding="max_length", return_tensors="pt")["input_ids"]
        return F.pad(ids, (0, 1), value=self.tok.pad_token_id)

    def text(self, texts):
        return self.m.encode_text(self.tokenize(texts).to(self.device), normalize=True)


if __name__ == "__main__":
    zeroshot_common.main(Conch, description=__doc__)
