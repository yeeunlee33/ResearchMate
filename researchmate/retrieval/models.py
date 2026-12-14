"""로컬 모델 실행(onnxruntime). torch 없이 CPU에서 돈다. 실행 비용 없음.

- 임베딩: nlpai-lab/KURE-v1 (bge-m3를 한국어 검색용으로 추가 학습). CLS 풀링 + 길이 1 정규화까지
  ONNX 그래프에 넣어 두어 출력이 곧 문장 벡터(1024차원)다. 질문·청크 모두 접두어 없음.
- 재정렬: dragonkue/bge-reranker-v2-m3-ko 크로스 인코더(정수 8비트). 질문·청크 쌍 점수 0~1.
  CPU에서 후보 20개에 10초 안팎이라 화면에서 켜고 끌 수 있게 한다.
모델 파일 만드는 법: scripts/export_onnx.py (torch가 있는 별도 환경에서 한 번 실행)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .. import config

EMBED_BATCH = 16
EMBED_DIM = 1024
RERANK_BATCH = 8


def _session(model_dir: Path, threads: int | None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])


class KureEmbedder:
    def __init__(self, model_dir: Path = config.KURE_DIR):
        from tokenizers import Tokenizer
        if not (model_dir / "model.onnx").exists():
            raise FileNotFoundError(f"임베딩 모델이 없습니다: {model_dir} (README '모델 준비' 참고)")
        info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=int(info.get("max_seq_length", 8192)))
        self.tok.enable_padding(pad_id=int(info.get("pad_id", 1)), pad_token="<pad>")
        self.sess = _session(model_dir, int(os.getenv("RM_EMBED_THREADS", "0")) or None)

    def encode(self, texts: list[str]) -> np.ndarray:
        """문장 목록 → (개수, 1024) float32, 길이 1"""
        out = []
        for s in range(0, len(texts), EMBED_BATCH):
            enc = self.tok.encode_batch(texts[s:s + EMBED_BATCH])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            out.append(self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, EMBED_DIM), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class Reranker:
    def __init__(self, model_dir: Path = config.RERANK_DIR):
        from tokenizers import Tokenizer
        if not (model_dir / "model.onnx").exists():
            raise FileNotFoundError(f"재정렬 모델이 없습니다: {model_dir} (README '모델 준비' 참고)")
        info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
        self.pad_id = int(info.get("pad_id", 1))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=int(info.get("max_length", 1024)))
        self.tok.no_padding()
        self.sess = _session(model_dir, int(os.getenv("RM_RERANK_THREADS", "8")))

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """질문-청크 쌍 점수(0~1). 길이가 비슷한 것끼리 묶어 빈칸(padding)을 줄인다."""
        encs = self.tok.encode_batch([(query, t) for t in texts])
        order = np.argsort([len(e.ids) for e in encs])
        out = np.zeros(len(texts), dtype=np.float32)
        for s in range(0, len(order), RERANK_BATCH):
            idx = order[s:s + RERANK_BATCH]
            n = max(len(encs[i].ids) for i in idx)
            ids = np.full((len(idx), n), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(idx), n), dtype=np.int64)
            for r, i in enumerate(idx):
                ids[r, :len(encs[i].ids)] = encs[i].ids
                mask[r, :len(encs[i].ids)] = 1
            out[idx] = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].reshape(-1)
        return out


_embedder: KureEmbedder | None = None
_reranker: Reranker | None = None


def get_embedder() -> KureEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = KureEmbedder()
    return _embedder


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker


def reranker_available() -> bool:
    return (config.RERANK_DIR / "model.onnx").exists()
