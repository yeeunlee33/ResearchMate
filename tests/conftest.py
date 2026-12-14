import hashlib
from pathlib import Path

import numpy as np
import pytest

from researchmate import config


@pytest.fixture(autouse=True)
def tmp_data(tmp_path, monkeypatch):
    """모든 테스트는 임시 데이터 폴더를 쓴다(실제 data/를 건드리지 않음)."""
    d = tmp_path / "data"
    for name, sub in [("DATA_DIR", ""), ("INBOX_DIR", "inbox"), ("REPORTS_DIR", "reports"), ("PARSED_DIR", "parsed"),
                      ("CLEAN_DIR", "clean"), ("CHUNKS_DIR", "chunks"), ("INDEX_DIR", "index")]:
        monkeypatch.setattr(config, name, d / sub if sub else d)
    monkeypatch.setattr(config, "DB_PATH", d / "test.db")
    return d


def make_pdf(path: Path, text: str = "테스트 리포트") -> Path:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


class FakeEmbedder:
    """단어 해시 기반 가짜 임베딩(모델 없이 검색 로직 시험용). 같은 단어가 많을수록 코사인이 크다."""
    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)

    def embed_query(self, text):
        return self.encode([text])[0]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def pdf_factory(tmp_path):
    counter = iter(range(1000))

    def make(text=None):
        i = next(counter)
        return make_pdf(tmp_path / f"r{i}.pdf", text or f"리포트 본문 {i}")
    return make
