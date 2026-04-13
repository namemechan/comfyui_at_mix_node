"""
AtMix - ComfyUI Custom Node
============================
@ 프리픽스가 붙은 토큰들을 자동으로 분리하여
각각의 Conditioning을 생성하고 Average 또는 Concat으로 합칩니다.

ComfyUI 내장 노드 동작 분석 기반:
- CLIPTextEncode  : clip.tokenize() → clip.encode_from_tokens(return_dict=True)
- ConditioningAverage : torch.lerp(cond_from, cond_to, strength), pooled도 lerp
- ConditioningConcat  : torch.cat([cond_to, cond_from], dim=1), extra는 cond_to 것 유지
"""

import re
import logging
import torch


# ─────────────────────────────────────────────
# 파싱 유틸리티
# ─────────────────────────────────────────────

def _expand_multi_at_groups(text: str) -> str:
    """
    하나의 괄호 그룹 안에 @ 토큰이 2개 이상 있을 때 개별 토큰으로 분리.

    예시:
        (@e, @f:0.8)  →  (@e:0.8), (@f:0.8)
        (@a, @b)      →  (@a), (@b)
        (@c:1.2)      →  그대로 유지 (단일이므로)
    """
    def _replacer(m: re.Match) -> str:
        inner = m.group(1)

        parts = [p.strip() for p in inner.split(',')]
        at_parts = [p for p in parts if '@' in p]

        if len(at_parts) <= 1:
            return m.group(0)

        weight_match = re.search(r':(\d+(?:\.\d+)?)\s*$', inner.strip())
        weight = weight_match.group(1) if weight_match else None

        expanded = []
        for ap in at_parts:
            base = re.sub(r':\d+(?:\.\d+)?\s*$', '', ap.strip())
            if weight:
                expanded.append(f'({base}:{weight})')
            else:
                expanded.append(f'({base})')

        return ', '.join(expanded)

    return re.sub(r'\(([^)]*@[^)]*@[^)]*)\)', _replacer, text)


def _is_at_token(token: str) -> bool:
    """토큰이 @ 토큰인지 판별."""
    return '@' in token


def _build_per_at_prompts(text: str) -> list[str]:
    """
    전처리된 텍스트에서 @ 토큰별 개별 프롬프트 목록을 반환.

    반환값: 각 @ 토큰에 대해 (공통 토큰들 + 해당 @ 토큰만) 으로 구성된
            프롬프트 문자열 리스트. @ 토큰이 없으면 원본 텍스트만 담긴 리스트.

    주의: 쉼표 사이의 공백을 그대로 유지하여 CLIP tokenizer 입력이
          수동으로 작성한 것과 동일하게 보장.
    """
    text = _expand_multi_at_groups(text)

    raw_parts = text.split(',')
    at_indices = {i for i, tok in enumerate(raw_parts) if _is_at_token(tok)}

    if not at_indices:
        return [text]

    prompts = []
    for at_idx in sorted(at_indices):
        kept = []
        for i, tok in enumerate(raw_parts):
            if i not in at_indices:
                kept.append(tok)
            elif i == at_idx:
                kept.append(tok)
        prompts.append(','.join(kept))

    return prompts


# ─────────────────────────────────────────────
# 노드 본체
# ─────────────────────────────────────────────

class AtMix:
    """
    @ 토큰 자동 분리 + Conditioning Blend 노드.

    입력 예시:
        quality, masterpiece, @token_a, @token_b, (@token_c:1.2), detailed

    내부 동작:
        1) '@' 포함 토큰 감지
        2) 각 @ 토큰별로 독립 프롬프트 생성 (공통 토큰 유지, 나머지 @ 제외)
        3) 각각 CLIPTextEncode 와 동일하게 인코딩
        4) Average 또는 Concat 으로 결합 → Conditioning 출력

    Average 방식:
        N개의 conditioning을 동등한 가중치로 산술평균.
        sequence 길이가 다를 경우 ConditioningAverage 와 동일하게
        짧은 쪽의 마지막 토큰 임베딩으로 패딩.
        pooled_output 도 동일 방식으로 평균.

    Concat 방식:
        ConditioningConcat 을 N-1회 체인한 것과 동일.
        torch.cat([...], dim=1) 순차 연결.
        extra dict (pooled_output 등)은 첫 번째 conditioning 것 유지.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "text": ("STRING", {
                    "multiline": True,
                    "default": "masterpiece, best quality, @token1, @token2, (@token3:1.1), detailed",
                }),
                "mode": (["average", "concat"],),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "conditioning"

    def _encode_single(self, clip, text: str):
        """
        ComfyUI CLIPTextEncode.encode() 와 완전히 동일:
            tokens = clip.tokenize(text)
            output = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
            cond   = output.pop("cond")
            return [[cond, output]]

        구버전 호환을 위해 return_dict 미지원 시 fallback.
        """
        tokens = clip.tokenize(text)
        try:
            output = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
            cond = output.pop("cond")
            return cond, output
        except TypeError:
            cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
            return cond, {"pooled_output": pooled}

    def _average(self, conditionings):
        """
        ComfyUI ConditioningAverage 분석:
            t0 = cond_from (짧으면 마지막 토큰으로 패딩)
            tw = torch.lerp(t0, t1, strength)
            pooled = torch.lerp(pooled_from, pooled_to, strength)

        N개를 동등 가중치로 평균 → arithmetic mean.
        (ConditioningAverage를 strength=1/N 으로 N번 체인하는 것과 동일한 결과)
        """
        conds  = [c for c, _ in conditionings]
        extras = [e for _, e in conditionings]

        max_len = max(c.shape[1] for c in conds)
        padded_conds = []
        for c in conds:
            if c.shape[1] < max_len:
                pad_len = max_len - c.shape[1]
                pad = c[:, -1:, :].expand(-1, pad_len, -1)
                c = torch.cat([c, pad], dim=1)
            padded_conds.append(c)

        cond_avg = torch.stack(padded_conds, dim=0).mean(dim=0)

        result_extra = extras[0].copy()
        pooled_list = [
            e["pooled_output"]
            for e in extras
            if "pooled_output" in e and e["pooled_output"] is not None
        ]
        if pooled_list:
            result_extra["pooled_output"] = torch.stack(pooled_list, dim=0).mean(dim=0)

        return ([[cond_avg, result_extra]],)

    def _concat(self, conditionings):
        """
        ComfyUI ConditioningConcat 분석:
            tw = torch.cat([t1, cond_from], dim=1)
            extra dict 는 conditioning_to (t1) 것 유지

        N개를 순서대로 cat:
            cat([c0, c1, c2, ...], dim=1)
        extra 는 첫 번째(c0) 것 유지 → ConditioningConcat 체인 결과와 동일.
        """
        cond_cat = torch.cat([c for c, _ in conditionings], dim=1)
        result_extra = conditionings[0][1].copy()
        return ([[cond_cat, result_extra]],)

    def encode(self, clip, text: str, mode: str):
        prompts = _build_per_at_prompts(text)

        if len(prompts) == 1:
            cond, extra = self._encode_single(clip, prompts[0])
            return ([[cond, extra]],)

        conditionings = []
        for prompt in prompts:
            cond, extra = self._encode_single(clip, prompt)
            conditionings.append((cond, extra))

        logging.info(
            f"[AtMix] {len(conditionings)}개 conditioning 생성 → {mode}"
        )

        if mode == "average":
            return self._average(conditionings)
        else:
            return self._concat(conditionings)


# ─────────────────────────────────────────────
# ComfyUI 등록
# ─────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "AtMix": AtMix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AtMix": "AT Mix (@)",
}
