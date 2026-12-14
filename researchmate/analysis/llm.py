"""LLM 인스턴스와 문서 메타데이터 도우미.

모델 이름이 claude-로 시작하면 Anthropic SDK로, 아니면 OpenAI로 호출한다.
어느 쪽이든 `프롬프트 | llm` 으로 이어 쓸 수 있고 .invoke()는 AIMessage(.content)를 돌려준다.
"""
from __future__ import annotations

import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda

from .. import config, usage


class LLMRefusal(RuntimeError):
    """모델이 안전 정책으로 답변을 거절했다."""


@lru_cache(maxsize=1)
def _anthropic_client():
    import anthropic
    return anthropic.Anthropic()          # ANTHROPIC_API_KEY (.env)


def _split_messages(value) -> tuple[str, list[dict]]:
    if isinstance(value, PromptValue):
        msgs: list[BaseMessage] = value.to_messages()
    elif isinstance(value, str):
        msgs = [HumanMessage(value)]
    else:
        msgs = list(value)
    system, out = [], []
    for m in msgs:
        if m.type == "system":
            system.append(m.content)
        else:
            out.append({"role": "assistant" if m.type == "ai" else "user", "content": m.content})
    return "\n\n".join(system), out


def claude_create(purpose: str, **kwargs):
    """Anthropic 메시지 호출 1회: 거절 시 대체 모델(지원 모델만), 사용량 기록, 거절이면 LLMRefusal.
    도구를 쓰는 Agent도 이 함수로 호출한다(응답 객체를 그대로 돌려준다)."""
    model = kwargs["model"]
    client = _anthropic_client()
    t0 = time.perf_counter()
    try:
        if model.startswith(("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")):
            # 안전 정책 거절 시 서버가 대체 모델로 다시 실행
            resp = client.beta.messages.create(**kwargs, betas=["server-side-fallback-2026-07-01"],
                                               fallbacks="default")
        else:
            resp = client.messages.create(**kwargs)
    except Exception as e:
        usage.record_call(purpose, model, seconds=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
        raise
    u = resp.usage
    usage.record_call(purpose, resp.model, u.input_tokens or 0, u.output_tokens or 0,
                      getattr(u, "cache_read_input_tokens", None) or 0,
                      getattr(u, "cache_creation_input_tokens", None) or 0,
                      seconds=time.perf_counter() - t0,
                      error="refusal" if resp.stop_reason == "refusal" else None)
    if resp.stop_reason == "refusal":
        raise LLMRefusal(getattr(resp.stop_details, "explanation", None) or "모델이 답변을 거절했습니다.")
    return resp


def _claude(model: str, effort: str, purpose: str):
    def call(value) -> AIMessage:
        system, messages = _split_messages(value)
        kwargs = dict(model=model, max_tokens=16000, messages=messages, output_config={"effort": effort})
        if system:
            kwargs["system"] = system
        resp = claude_create(purpose, **kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return AIMessage(text, response_metadata={"model": resp.model, "usage": resp.usage.to_dict()})
    return RunnableLambda(call)


def _openai(model: str, purpose: str):
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=model, temperature=0)

    def call(value) -> AIMessage:
        t0 = time.perf_counter()
        try:
            msg = llm.invoke(value)
        except Exception as e:
            usage.record_call(purpose, model, seconds=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
            raise
        um = msg.usage_metadata or {}
        cached = (um.get("input_token_details") or {}).get("cache_read") or 0
        usage.record_call(purpose, model, (um.get("input_tokens") or 0) - cached, um.get("output_tokens") or 0,
                          cached, seconds=time.perf_counter() - t0)
        return msg
    return RunnableLambda(call)


def _make(model: str, effort: str, purpose: str):
    if model.startswith("claude-"):
        return _claude(model, effort, purpose)
    return _openai(model, purpose)


def llm_fast():
    """질문 분석(짧은 JSON)."""
    return _make(config.LLM_FAST, "low", "fast")


def llm_strong():
    """답변·보고서 작성."""
    return _make(config.LLM_STRONG, "medium", "strong")


def get_firm(doc: Document) -> str:
    v = doc.metadata.get("source_firm")
    return v.strip() if isinstance(v, str) and v.strip() else "알 수 없음"
