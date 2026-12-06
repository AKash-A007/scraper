"""Stage 6 - RELEVANCE (CLIP zero-shot) + semantic dedup.

score = softmax probability mass on the group's `positive` prompts vs its `negative` prompts.
Frames below relevance.min_score are dropped. CLIP embeddings are also compared against every
embedding ever exported: cosine >= clip_cosine_threshold => same scene (different crop/zoom/colour)."""
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("relevance")


class RelevanceFilter:
    def __init__(self, cfg, emb_path: Path):
        import open_clip  # lazy: pipeline runs without torch when relevance is disabled
        import torch
        r = cfg["relevance"]
        self.torch, self.cfg, self.emb_path = torch, cfg, emb_path
        dev = r["device"]
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = dev
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(r["model"], pretrained=r["pretrained"])
        self.model = self.model.to(dev).eval()
        self.tokenizer = open_clip.get_tokenizer(r["model"])
        self.text_cache = {}
        self.bank = np.load(emb_path) if emb_path.exists() else None
        log.info("CLIP %s on %s; %d stored embeddings", r["model"], dev, 0 if self.bank is None else len(self.bank))

    def _text(self, group):
        key = (group["name"], tuple(group["positive"]), tuple(group["negative"]))  # re-encode if prompts edited
        if key not in self.text_cache:
            prompts = group["positive"] + group["negative"]
            with self.torch.no_grad():
                t = self.model.encode_text(self.tokenizer(prompts).to(self.device))
                t = t / t.norm(dim=-1, keepdim=True)
            self.text_cache[key] = (t, len(group["positive"]))
        return self.text_cache[key]

    def score(self, frames, group):
        t, npos = self._text(group)
        bs = self.cfg["relevance"]["batch_size"]
        for i in range(0, len(frames), bs):
            chunk = frames[i:i + bs]
            ims = [self.preprocess(Image.fromarray(cv2.cvtColor(f["img"], cv2.COLOR_BGR2RGB))) for f in chunk]
            with self.torch.no_grad():
                e = self.model.encode_image(self.torch.stack(ims).to(self.device))
                e = e / e.norm(dim=-1, keepdim=True)
                probs = (100.0 * e @ t.T).softmax(dim=-1)
            pos = probs[:, :npos].sum(dim=1).float().cpu().numpy()
            e = e.float().cpu().numpy().astype(np.float16)
            for f, s, emb in zip(chunk, pos, e):
                f["relevance"], f["emb"] = float(s), emb
        return frames

    def filter(self, frames, group):
        """-> (kept_frames, new_embeddings, stats)"""
        thr, ms = self.cfg["dedup"]["clip_cosine_threshold"], self.cfg["relevance"]["min_score"]
        self.score(frames, group)
        bank = None if self.bank is None else self.bank.astype(np.float32)
        out, new, st = [], [], {"irrelevant": 0, "dup_semantic": 0}
        for f in frames:
            if f["relevance"] < ms:
                st["irrelevant"] += 1
                continue
            e = f["emb"].astype(np.float32)
            if (bank is not None and len(bank) and float((bank @ e).max()) >= thr) or \
               (new and float((np.stack(new).astype(np.float32) @ e).max()) >= thr):
                st["dup_semantic"] += 1
                continue
            new.append(f["emb"])
            out.append(f)
        return out, new, st

    def commit(self, new_embs):
        if not new_embs:
            return
        add = np.stack(new_embs)
        self.bank = add if self.bank is None else np.concatenate([self.bank, add])
        tmp = self.emb_path.with_name(self.emb_path.stem + ".tmp.npy")
        np.save(tmp, self.bank)
        tmp.replace(self.emb_path)  # atomic
