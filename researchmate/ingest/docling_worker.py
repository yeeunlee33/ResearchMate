"""Docling 파싱 작업자. Docling 전용 가상환경(.venv-docling)에서 단독으로 실행된다.

이 파일은 researchmate 패키지를 import하지 않는다(다른 가상환경에서 실행되므로).
  python docling_worker.py <pdf> <out.json>

설정: OCR 끔(텍스트 레이어 사용), 표 구조 인식 TableFormer ACCURATE + cell matching.
  증권사 리포트는 텍스트 레이어가 있는 PDF라 OCR이 필요 없고, 표의 숫자를 보존하는 것이 중요하다.
출력: Docling 문서 dict(JSON). 임시 파일에 쓴 뒤 이름을 바꿔, 중간에 꺼져도 반쯤 쓴 파일이 남지 않는다.
"""
import json
import os
import sys
import time
from pathlib import Path


def make_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def main():
    pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
    t0 = time.perf_counter()
    doc = make_converter().convert(str(pdf)).document
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(doc.export_to_dict(), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({"pages": len(doc.pages), "seconds": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()
