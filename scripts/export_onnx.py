"""검색 모델을 ONNX로 변환한다. torch가 있는 별도 환경에서 한 번만 실행한다(앱 환경에는 torch를 두지 않음).

  uv venv .venv-export --python 3.12
  uv pip install --python .venv-export torch sentence-transformers onnx onnxscript onnxruntime
  .venv-export/Scripts/python scripts/export_onnx.py all

결과 (models/, gitignore)
  kure-onnx/                  : nlpai-lab/KURE-v1. CLS 풀링 + 길이 1 정규화까지 그래프에 포함 → 출력이 곧 문장 벡터
  bge-reranker-ko-onnx-int8/  : dragonkue/bge-reranker-v2-m3-ko. 출력 sigmoid(logit) 0~1, 정수 8비트로 축소
변환 후 같은 문장으로 torch 결과와 비교해(코사인·점수 차이) 출력한다.
"""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
KURE = "nlpai-lab/KURE-v1"
RERANK = "dragonkue/bge-reranker-v2-m3-ko"
RERANK_MAX_LEN = 1024
SAMPLES = ["삼성전자 목표주가는?", "현대차의 하반기 판매 가정은 이전 리포트보다 낮아졌다", "HBM 공급 부족이 이어질 전망이다"]


def _tokenizer_json(model, repo: str, dst: Path):
    snap = Path(model.config._name_or_path)
    src = snap / "tokenizer.json" if (snap / "tokenizer.json").exists() else None
    if src is None:
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(repo, "tokenizer.json"))
    shutil.copy(src, dst / "tokenizer.json")


def _export(wrap, enc, path: Path, out_name: str):
    import torch
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(wrap, (enc["input_ids"], enc["attention_mask"]), str(path),
                          input_names=["input_ids", "attention_mask"], output_names=[out_name],
                          dynamic_shapes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
                          dynamo=True, external_data=True, optimize=True)
    print(f"  ONNX 변환 {time.time() - t0:.0f}초")


def export_kure():
    import numpy as np
    import onnxruntime as ort
    import torch
    from sentence_transformers import SentenceTransformer

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(h, dim=-1)

    st = SentenceTransformer(KURE, device="cpu")
    d = MODELS / "kure-onnx"
    d.mkdir(parents=True, exist_ok=True)
    model, tok = st[0].auto_model.eval(), st.tokenizer
    enc = tok(SAMPLES[:2], padding=True, return_tensors="pt")
    _export(Wrap(model), enc, d / "model.onnx", "sentence_embedding")
    _tokenizer_json(model, KURE, d)
    json.dump({"source": KURE, "pooling": "cls", "normalize": True, "max_seq_length": st.max_seq_length,
               "pad_id": tok.pad_token_id}, open(d / "info.json", "w"), indent=1)

    ref = st.encode(SAMPLES, normalize_embeddings=True)
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    e = tok(SAMPLES, padding=True, return_tensors="np")
    got = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0]
    print(f"  torch 대비 코사인 최소 {float((ref * got).sum(1).min()):.6f}")


def export_reranker():
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sentence_transformers import CrossEncoder

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return torch.sigmoid(self.m(input_ids=input_ids, attention_mask=attention_mask).logits[:, 0])

    ce = CrossEncoder(RERANK, max_length=RERANK_MAX_LEN, device="cpu")
    full = MODELS / "bge-reranker-ko-onnx"
    d = MODELS / "bge-reranker-ko-onnx-int8"
    full.mkdir(parents=True, exist_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    model, tok = ce.model.eval(), ce.tokenizer
    enc = tok([(SAMPLES[0], SAMPLES[1])] * 2, padding=True, return_tensors="pt")
    _export(Wrap(model), enc, full / "model.onnx", "score")
    quantize_dynamic(str(full / "model.onnx"), str(d / "model.onnx"), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"], use_external_data_format=False)
    _tokenizer_json(model, RERANK, d)
    json.dump({"source": RERANK, "output": "sigmoid(logit)", "max_length": RERANK_MAX_LEN, "pad_id": tok.pad_token_id,
               "quantized": "dynamic int8 (MatMul, Gemm)"}, open(d / "info.json", "w"), indent=1)
    shutil.rmtree(full)   # 원래 크기 모델은 지운다(약 2GB)

    pairs = [(SAMPLES[0], s) for s in SAMPLES]
    ref = ce.predict(pairs)
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    e = tok(pairs, padding=True, return_tensors="np")
    got = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0]
    print(f"  torch 대비 점수 차이 최대 {float(np.abs(ref - got.reshape(-1)).max()):.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "kure"):
        print("KURE-v1 변환")
        export_kure()
    if what in ("all", "reranker"):
        print("bge-reranker-v2-m3-ko 변환")
        export_reranker()
