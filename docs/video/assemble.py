"""시연 영상 한 편을 만든다: 내레이션 TTS + 모션그래픽(motion.html) + 앱 녹화 클립.
사용: python assemble.py <녹화 폴더> <작업 폴더> <결과 mp4>
- TTS: edge-tts(무료, ko-KR-SunHiNeural). 문장마다 따로 만들어 화면이 바뀌는 시점에 붙인다.
- 모션그래픽: 문장이 시작하는 시각에 그 문장의 화면이 나오도록 장면 시간을 구간별로 늘이거나 줄여 다시 렌더링한다.
- 클립: 브라우저 탭·주소창을 잘라 내고, 답을 기다리는 구간은 빼고, 내레이션이 길면 마지막 화면을 멈춰 둔다.
대본: docs/영상_내레이션.md (문구를 바꾸면 여기 SCRIPT도 같이 바꾼다)"""
import asyncio, hashlib, subprocess, sys, time, wave
from pathlib import Path

import numpy as np
import edge_tts
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from render import open_scene, shot, FPS

FF = imageio_ffmpeg.get_ffmpeg_exe()
VOICE, RATE = "ko-KR-SunHiNeural", "+8%"
SR = 48000
GAP = 0.45            # 문장 사이 쉼(초)
FONT = "C\\:/Windows/Fonts/malgunbd.ttf"

# 모션그래픽: (장면 번호, [(장면 안에서 그 화면이 나오는 초, 문장)])
# 클립: (파일 이름 끝, [(원본 시작초, 원본 끝초, 문장, 자막 또는 None)])
SCRIPT = [
    ("motion", "1", [
        (0.3, "안녕하세요, ResearchMate를 소개하겠습니다."),
        (2.4, "여러 증권사 리포트를 직접 찾아 비교하는 개인 투자자와 금융 학습자를 위한 서비스입니다."),
        (5.3, "증권사 리포트는 한 산업에도 매주 여러 건이 나옵니다."),
        (8.4, "증권사마다 의견이 어떻게 다른지, 지난 전망과 무엇이 달라졌는지 보려면 리포트를 하나씩 열어 직접 맞춰 봐야 합니다."),
        (15.8, "AI에게 물으면 답은 금방 나오지만, 그 숫자가 어느 리포트 몇 쪽에 있는지는 다시 찾아야 합니다."),
        (25.2, "설문에서도 여섯 명 중 다섯 명이 의견 비교와 변화 파악을 어려운 점으로 꼽았고,"),
        (29.2, "AI를 쓸 때는 출처 확인과 지어낸 내용을 가장 불편해했습니다."),
        (33.8, "ResearchMate는 이 문제를 세 가지로 풉니다."),
        (35.9, "첫째, 모든 답에 증권사, 발간일, 쪽까지 출처를 붙입니다."),
        (40.4, "둘째, 여러 리포트를 한 번에 찾아 증권사별, 시간순으로 비교합니다."),
        (44.9, "셋째, 관심 주제의 새 리포트는 Agent가 먼저 읽고 달라진 점만 알려 줍니다."),
        (49.9, "그리고 자료에 없는 내용은 지어내지 않고 보류합니다."),
    ]),
    ("motion", "2", [
        (0.5, "분석 범위는 반도체와 자동차 두 산업, 증권사 열두 곳의 리포트 오십 건입니다."),
        (12.2, "리포트는 주로 네이버 증권 리서치에서, 일부는 한경 컨센서스에서 공개 페이지를 통해 직접 내려받았습니다."),
        (19.8, "두 사이트 모두 자동 수집을 막고 있어서 크롤링은 하지 않았고,"),
        (26.8, "원문 PDF는 다시 배포하지 않고 원문 링크로만 안내합니다."),
    ]),
    ("motion", "3", [
        (0.5, "시스템은 세 부분으로 되어 있습니다."),
        (3.0, "첫째는 리포트 처리입니다. PDF를 올리면 증권사와 발간일을 자동으로 읽고,"),
        (7.2, "Docling으로 표의 행과 열까지 살려서 글자를 뽑습니다."),
        (11.2, "머리글이나 법적 고지 같은 군더더기를 지운 뒤,"),
        (14.2, "문서 구조에 맞춰 조각으로 나누고,"),
        (16.7, "한국어 임베딩 모델 KURE와 키워드 검색 BM25로 색인합니다."),
        (20.0, "둘째는 질의응답입니다."),
        (22.7, "Claude Haiku가 질문의 유형과 산업, 기간, 증권사를 파악하고,"),
        (27.2, "의미 검색과 키워드 검색을 섞어 근거를 찾습니다."),
        (31.2, "Claude Sonnet은 그 근거만 가지고 답을 쓰고 출처를 붙입니다."),
        (36.0, "셋째는 Agent입니다. 관심 주제와 맞는 새 리포트가 등록되면, Agent가 조회와 검색, 저장 도구를 스스로 골라 쓰면서 브리핑을 만듭니다."),
        (49.5, "각 단계는 후보끼리 비교 실험해서 골랐습니다. 표는 제목과 수치가 떨어지면 의미를 잃어서 표 구조를 살려 나눴고,"),
        (53.0, "의미 검색만으로는 기업명 같은 정확한 단어를 놓쳐서 키워드 검색을 함께 씁니다."),
    ]),
    ("motion", "3b", [
        (0.5, "구성 요소의 연결을 보면, Streamlit 화면이 Python 모듈을 직접 호출하는 구조입니다."),
        (6.0, "문서 조각과 벡터는 ChromaDB에,"),
        (8.0, "처리 상태와 관심 설정, 브리핑과 도구 호출 기록, 비용은 SQLite에 남깁니다."),
        (12.0, "질의응답과 Agent는 같은 검색 모듈을 써서, 앱에서 확인한 검색 품질이 Agent에도 그대로 이어집니다."),
        (15.5, "검색과 임베딩은 이 컴퓨터 안에서 돌아가 무료이고, 외부로 나가는 건 Claude API 호출뿐입니다."),
    ]),
    ("clip", "19-55-04", [
        (0.0, 8.0, "먼저 필수 기능인 질의응답입니다. 리포트에 나온 숫자를 물어보겠습니다. EU의 하이브리드 수입 제한으로 한국 수출 물량이 몇 대로 묶이는지 묻습니다.", None),
        (30.0, 39.0, "질문은 사실 확인 유형으로 분류됐고, 답은 육만 칠천구백이십사 대입니다.", "실제 답변까지 약 19초 · 기다리는 부분은 줄였습니다"),
        (39.0, 48.0, "오른쪽 참고 리포트에는 이 숫자가 어느 증권사의 몇 월 며칠 리포트, 몇 쪽에서 왔는지 번호별로 정리됩니다.", None),
        (48.0, 63.0, "근거 구간을 펼치면 AI가 실제로 읽은 원문 조각이 그대로 나와서, 숫자가 원문에 있는지 바로 확인할 수 있습니다.", None),
        (64.0, 71.0, "원문 보기를 누르면 리포트가 게시된 원래 페이지로 이동합니다.", None),
    ]),
    ("clip", "20-35-25", [
        (0.0, 7.0, "이번에는 여러 리포트를 시간 순서로 비교하는 질문입니다. 유진투자증권 기준으로 현대차의 9월과 11월 글로벌 판매를 비교해 보겠습니다.", None),
        (24.0, 33.0, "10월에 나온 9월 판매 리포트와 12월에 나온 11월 판매 리포트를 각각 출처로 들고 와서, 감소폭이 16퍼센트에서 5.9퍼센트로 줄었다고 정리합니다.", "실제 답변까지 약 15초 · 기다리는 부분은 줄였습니다"),
        (44.0, 53.0, "리포트를 한 건씩 열지 않아도 변화를 한 번에 볼 수 있고, 필요하면 원문으로 바로 넘어가 확인할 수 있습니다.", None),
    ]),
    ("clip", "20-15-26", [
        (3.5, 15.5, "자료에 없는 걸 물으면 어떨까요? 조선업은 분석 범위 밖이라서, 지어내지 않고 지원하지 않는 산업이라고 안내합니다.", None),
    ]),
    ("motion", "7", [
        (0.5, "다음은 선택 기능인 Agent입니다."),
        (1.7, "Agent가 없으면 새 리포트 중 관련 있는 것을 고르고, 읽고, 지난 리포트와 숫자를 비교해 변화를 정리하는 일을 매번 직접 해야 합니다."),
        (7.9, "Agent를 쓰면 관심 주제만 정해 두면 됩니다. 앱에 새로 등록된 리포트 중 맞는 것을 골라 이 과정을 한 번에 처리하고, 달라진 점만 근거와 함께 알려 줍니다."),
        (14.6, "관심 주제와 맞지 않는 리포트에는 Agent를 실행하지 않아 비용이 들지 않고,"),
        (18.2, "맞는 리포트에서는 Agent가 쓸 도구와 검색 조건을 고르고, 결과를 보고 더 찾을지 끝낼지 스스로 정합니다. 달라진 점이 있을 때만 브리핑합니다."),
        (22.9, "조회 횟수와 시간에는 상한을 두었습니다."),
    ]),
    ("clip", "20-02-48", [
        (2.0, 7.5, "관심 주제는 자동차 산업의 글로벌 판매와 관세로 정해 두었습니다.", None),
        (10.0, 20.0, "실행하기 전에 확인할 리포트 수와 예상 비용을 먼저 보여 줍니다. 한 건에 6에서 8센트 정도입니다.", None),
        (22.0, 25.0, "관세가 일정표에만 잠깐 나온 리포트는, 알릴 내용이 없다고 판단해 브리핑하지 않았습니다.", None),
        (30.0, 37.0, "유진투자증권의 11월 판매 리포트는 브리핑했습니다. 현대차의 감소폭이 9월보다 줄었다는 변화와, 하나증권 12월 2일 리포트와의 비교가 들어 있습니다. 브리핑에 나온 수치 열다섯 개는 모두 원문과 일치했습니다.", None),
        (37.0, 45.0, "근거는 Agent가 실제로 확인한 리포트와 쪽만 인정하고, 확인하지 못한 내용은 따로 적습니다.", None),
        (45.0, 53.5, "실행 기록을 보면, 과거 브리핑이 없자 Agent가 유진의 9월 리포트와 하나증권 리포트를 스스로 찾아 비교했습니다. 추천 질문을 누르면 바로 질의응답으로 이어집니다.", None),
    ]),
    ("clip", "20-10-25", [
        (4.0, 17.0, "새 리포트는 PDF만 올리면 증권사와 발간일을 자동으로 채웁니다. 이 파일은 네이버에서 받은 리포트를 한경에서 다시 받은 것인데, 파일은 달라도 본문이 같아서 올리자마자 이미 등록된 리포트라고 알려 줍니다.", None),
    ]),
    ("motion", "10", [
        (0.5, "성능은 평가 질문 61개로 쟀습니다. 답이 있는 질문 57개와 자료에 없는 질문 4개이고, 정답이 있는 쪽까지 원문에서 직접 확인해 두었습니다."),
        (7.4, "답이 있는 57문항에서 정답 리포트가 검색 1위로 나오는 비율은 94.7퍼센트, 상위 세 개 안에는 모두 들어옵니다."),
        (14.8, "같은 57문항으로 답변까지 만들어 보면, 처음에는 정답 리포트를 출처로 쓴 비율이 81퍼센트였습니다."),
        (17.5, "원인을 찾아보니 질문 속 11월 판매 같은 날짜를 리포트 발간일로 잘못 걸렀기 때문이었고,"),
        (23.0, "이 규칙을 고쳐 98퍼센트가 됐습니다."),
        (30.2, "자료에 없는 질문 4개는 모두 지어내지 않고 보류했고,"),
        (35.0, "답이 있는 57문항의 답변을 원문과 하나하나 대조해 보니"),
        (40.8, "원문에 없는 숫자를 만들어 낸 답은 하나도 없었습니다."),
    ]),
    ("motion", "11", [
        (0.5, "한계도 있습니다. 표지의 작은 표에만 있는 숫자나 LGES 같은 약칭은 아직 놓칠 때가 있고, 설문 응답자도 여섯 명뿐이었습니다."),
        (7.0, "앞으로 쪽 단위 검색을 다듬고, 산업을 넓히고, 실제 사용자 의견으로 개선하려 합니다."),
        (17.2, "이상 ResearchMate였습니다. 감사합니다."),
    ]),
]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-2000:])


def tts(text, path: Path) -> np.ndarray:
    """문장 하나를 음성으로. 같은 문장은 다시 만들지 않는다."""
    text = text.replace("ResearchMate", "리서치메이트")   # 영어 이름은 한글로 읽게 한다
    # 파일 이름에 문장 해시를 넣어, 문장을 고치면 그 문장만 새로 만든다
    path = path.with_name(f"{path.name}_{hashlib.md5((VOICE + RATE + text).encode()).hexdigest()[:8]}")
    wav = path.with_suffix(".wav")
    if not wav.exists():
        mp3 = path.with_suffix(".mp3")
        for attempt in range(5):        # 네트워크가 잠깐 끊겨도 다시 시도
            try:
                asyncio.run(edge_tts.Communicate(text, VOICE, rate=RATE).save(str(mp3))); break
            except Exception:
                if attempt == 4: raise
                time.sleep(3 * (attempt + 1))
        run([FF, "-y", "-i", str(mp3), "-ar", str(SR), "-ac", "1", str(wav)])
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(samples.astype(np.int16).tobytes())


def place(clips_at, total):
    """(시작초, 음성) 목록을 길이 total초의 트랙 하나로."""
    track = np.zeros(int(total * SR) + 1, np.int32)
    for t, s in clips_at:
        i = int(t * SR); track[i:i + len(s)] += s[:len(track) - i]
    return np.clip(track, -32768, 32767)


def mux(video, audio, out, vf=None):
    cmd = [FF, "-y", "-i", str(video), "-i", str(audio)]
    if vf: cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2", "-shortest", str(out)]
    run(cmd)


def motion_piece(browser, scene, lines, work, idx):
    """문장이 시작하는 시각 = 그 화면이 나오는 시각이 되도록 장면 시간을 구간별로 늘이거나 줄인다."""
    voices = [tts(text, work / f"tts_{idx:02d}_{k:02d}") for k, (_, text) in enumerate(lines)]
    page, length = open_scene(browser, scene)
    out_t, t = [], 0.6
    for v in voices:
        out_t.append(t); t += len(v) / SR + GAP
    end_out = t + max(1.5, min(length - lines[-1][0] - (len(voices[-1]) / SR), 4.0))
    knots_out = [0.0] + out_t + [end_out]
    knots_scene = [0.0] + [a for a, _ in lines] + [length]
    if knots_scene[1] == 0.0:           # 첫 문장이 0초에 걸려 있으면 겹치는 점을 뺀다
        knots_out.pop(0); knots_scene.pop(0)
    raw = work / f"p{idx:02d}_v.mp4"
    ff = subprocess.Popen([FF, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(raw)],
                          stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(int(end_out * FPS)):
        t_scene = float(np.interp(i / FPS, knots_out, knots_scene))
        for attempt in range(3):        # 드물게 스크린샷이 시간 초과되면 다시 찍는다
            try:
                frame = shot(page, t_scene); break
            except Exception:
                if attempt == 2: raise
        ff.stdin.write(frame.tobytes())
    ff.stdin.close(); ff.wait(); page.close()
    aud = work / f"p{idx:02d}_a.wav"; write_wav(aud, place(list(zip(out_t, voices)), end_out))
    out = work / f"p{idx:02d}.mp4"; mux(raw, aud, out)
    return out, end_out


def clip_piece(src_dir, name, beats, work, idx):
    """원본 구간마다: 탭·주소창 자르기 → 1920x1080 → 내레이션이 더 길면 마지막 화면 정지 → 자막."""
    src = src_dir / f"ResearchMate - Chrome 2026-12-15 {name}.mp4"
    parts, total = [], 0.0
    for k, (a, b, text, caption) in enumerate(beats):
        v = tts(text, work / f"tts_{idx:02d}_{k:02d}")
        dur = max(b - a, 0.3 + len(v) / SR + 0.6)
        vf = (f"crop=2448:1290:0:150,scale=1920:-2,pad=1920:1080:0:(oh-ih)/2:white,fps={FPS},"
              f"tpad=stop_mode=clone:stop_duration={dur - (b - a) + 0.1:.2f},trim=duration={dur:.2f}")
        if caption:
            cap = work / f"cap_{idx:02d}_{k:02d}.txt"; cap.write_text(caption, encoding="utf-8")
            capf = str(cap.resolve()).replace("\\", "/").replace(":", "\\:")
            vf += (f",drawtext=fontfile='{FONT}':textfile='{capf}':fontsize=34:fontcolor=white:"
                   f"box=1:boxcolor=0x0d1120@0.82:boxborderw=20:x=w-tw-70:y=h-th-80:enable='lt(t,4)'")
        vid = work / f"p{idx:02d}_{k:02d}_v.mp4"
        run([FF, "-y", "-ss", str(a), "-to", str(b), "-i", str(src), "-an", "-vf", vf,
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(vid)])
        aud = work / f"p{idx:02d}_{k:02d}_a.wav"; write_wav(aud, place([(0.3, v)], dur))
        out = work / f"p{idx:02d}_{k:02d}.mp4"; mux(vid, aud, out)
        parts.append(out); total += dur
    return parts, total


def main():
    src_dir, work, final = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    # 음성은 브라우저를 열기 전에 모두 만든다(Playwright가 돌아가는 동안에는 asyncio.run을 쓸 수 없다)
    for idx, (kind, key, lines) in enumerate(SCRIPT):
        for k, line in enumerate(lines):
            tts(line[1] if kind == "motion" else line[2], work / f"tts_{idx:02d}_{k:02d}")
    print("TTS 완료", flush=True)
    pieces, clock = [], 0.0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        for idx, (kind, key, lines) in enumerate(SCRIPT):
            if kind == "motion":
                out, d = motion_piece(browser, key, lines, work, idx); pieces.append(out)
            else:
                outs, d = clip_piece(src_dir, key, lines, work, idx); pieces += outs
            print(f"{idx:2d} {kind:6s} {key:9s} {clock // 60:.0f}:{clock % 60:04.1f} + {d:5.1f}s", flush=True)
            clock += d
        browser.close()
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{q.resolve().as_posix()}'\n" for q in pieces), encoding="utf-8")
    run([FF, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(final)])
    print(final, f"{clock // 60:.0f}분 {clock % 60:.0f}초")


if __name__ == "__main__":
    main()
