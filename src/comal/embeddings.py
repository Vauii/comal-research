"""Frozen BGE embeddings in dataset order."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_LENGTH = 512
OVERLAP = 64
DIM = 768


def _fingerprint(data):
    digest = sha256()
    for row in data:
        for text in (row.prompt, *row.responses):
            encoded = text.encode()
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


@dataclass
class Embeddings:
    prompts: np.ndarray
    responses: np.ndarray
    fingerprint: str

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, prompts=self.prompts, responses=self.responses,
                 fingerprint=self.fingerprint, model=MODEL, revision=REVISION,
                 max_length=MAX_LENGTH, overlap=OVERLAP)
        tmp.replace(path)

    @classmethod
    def load(cls, path, data):
        with np.load(path, allow_pickle=False) as archive:
            if (archive["model"] != MODEL or archive["revision"] != REVISION
                    or archive["max_length"] != MAX_LENGTH or archive["overlap"] != OVERLAP):
                raise ValueError("Encoder settings differ from the saved settings")
            key = _fingerprint(data)
            if key != str(archive["fingerprint"]):
                raise ValueError("Dataset texts or their order have changed")
            return cls(archive["prompts"], archive["responses"], key)


def encode(data, batch_size=16):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for FP16 inference")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).cuda().eval()
    special = tokenizer.num_special_tokens_to_add(pair=False)
    texts = [text for row in data for text in (row.prompt, *row.responses)]
    vectors = np.empty((len(texts), DIM), dtype=np.float32)
    total_chunks = 0

    with torch.inference_mode():
        for start in range(0, len(texts), 5000):
            block = texts[start:start + 5000]
            tokens = tokenizer(block, max_length=MAX_LENGTH, truncation=True,
                               stride=OVERLAP, return_overflowing_tokens=True,
                               return_attention_mask=False, return_token_type_ids=False)
            ids = tokens.input_ids
            owners = np.asarray(tokens.overflow_to_sample_mapping)
            total_chunks += len(ids)
            # Batch similar lengths, then restore the original chunk order.
            order = np.argsort([len(seq) for seq in ids])
            chunks = torch.empty((len(ids), DIM), dtype=torch.float32)
            for offset in range(0, len(order), batch_size):
                indices = order[offset:offset + batch_size]
                rows = [ids[i] for i in indices]
                padded = [r + [tokenizer.pad_token_id] * (len(rows[-1]) - len(r)) for r in rows]
                x = torch.tensor(padded, device="cuda")
                mask = x.ne(tokenizer.pad_token_id).long()
                cls = model(input_ids=x, attention_mask=mask).last_hidden_state[:, 0]
                chunks[indices] = F.normalize(cls.float()).cpu()

            first, counts = np.unique(owners, return_index=True, return_counts=True)[1:]
            result = chunks[first]
            for i in np.flatnonzero(counts > 1):
                a, b = first[i], first[i] + counts[i]
                weights = torch.tensor([len(r) - special for r in ids[a:b]], dtype=torch.float32)
                weights[1:] -= OVERLAP
                result[i] = F.normalize(weights @ chunks[a:b], dim=0)
            vectors[start:start + len(block)] = result.numpy()
            print(f"{start + len(block):,}/{len(texts):,} texts | {total_chunks:,} chunks", flush=True)

    vectors = vectors.reshape(len(data), 5, DIM)
    return Embeddings(vectors[:, 0], vectors[:, 1:], _fingerprint(data))
