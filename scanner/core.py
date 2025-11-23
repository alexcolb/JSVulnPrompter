from __future__ import annotations

import httpx
from openai import OpenAI
import tiktoken
from pydantic import BaseModel, Field, model_validator
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DEPLOYMENTS = [
    "o3-mini-2025-01-31",
    "gpt-4o-mini-2024-07-18",
    "gpt-4.1-2025-04-14",
]

MODEL_ENCODINGS = {
    "o3-mini-2025-01-31": "cl100k_base",
    "gpt-4o-mini-2024-07-18": "cl100k_base",
    "gpt-4.1-2025-04-14": "cl100k_base",
}

HTTP_API_REQUEST_TIMEOUT = 60

class PrecheckTokensExceededException(Exception):
    pass

def get_client(api_base: str, api_key: str, deployment: str, timeout: int = HTTP_API_REQUEST_TIMEOUT) -> OpenAI:
    prefix = f"/v1/openai/deployments/{deployment}/chat/completions"

    def rewrite(req: httpx.Request) -> None:
        if req.url.path == "/chat/completions":
            req.url = req.url.copy_with(path=prefix)

    client = OpenAI(
        base_url=api_base,
        api_key=False,
        default_headers={"Ocp-Apim-Subscription-Key": api_key},
        http_client=httpx.Client(event_hooks={"request": [rewrite]}, timeout=timeout),
    )
    return client

def count_tokens(text: str, model: str) -> int:
    enc = tiktoken.get_encoding(MODEL_ENCODINGS.get(model, "cl100k_base"))
    return len(enc.encode(text or ""))

class VulnerabilityType(str, Enum):
    DOM_XSS = "DOM_XSS"
    UNSAFE_EVAL = "UNSAFE_EVAL"
    OPEN_REDIRECT_COOKIE = "OPEN_REDIRECT_COOKIE"
    PERSISTENT_XSS = "PERSISTENT_XSS"
    PROTOTYPE_POLLUTION = "PROTOTYPE_POLLUTION"
    VULNERABLE_DEPENDENCY = "VULNERABLE_DEPENDENCY"
    REGEXP_DENIAL_OF_SERVICE = "REGEXP_DENIAL_OF_SERVICE"
    OTHER = "OTHER"

class CodeSpan(BaseModel):
    file: str = Field(min_length=1)
    line: Optional[int] = Field(default=None, ge=1)
    col: Optional[int] = Field(default=None, ge=1)
    end_line: Optional[int] = Field(default=None, ge=1)
    end_col: Optional[int] = Field(default=None, ge=1)
    snippet: Optional[str] = Field(default=None, max_length=320)
    original_file: Optional[str] = Field(default=None)
    original_line: Optional[int] = Field(default=None, ge=1)
    original_col: Optional[int] = Field(default=None, ge=1)

class Finding(BaseModel):
    type: VulnerabilityType
    code_location: CodeSpan
    mitigation: str = Field(min_length=1, max_length=240)
    confidence: float = Field(ge=0.0, le=1.0)
    pattern: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=240)

class FindingsResponse(BaseModel):
    findings: List[Finding]

    @model_validator(mode="after")
    def _post(self):
        seen = set()
        cleaned: List[Finding] = []
        for f in self.findings:
            f.code_location.file = f.code_location.file.strip()
            if f.code_location.original_file:
                f.code_location.original_file = f.code_location.original_file.strip()
            key = (
                f.type,
                f.code_location.file,
                f.code_location.line,
                f.code_location.col,
                (f.code_location.snippet or "").strip()
            )
            if key in seen:
                continue
            seen.add(key)
            if f.type == VulnerabilityType.OTHER and not f.note:
                f.note = "Uncategorized issue"
            if f.code_location.snippet and len(f.code_location.snippet) > 320:
                f.code_location.snippet = f.code_location.snippet[:320]
            cleaned.append(f)
        self.findings = cleaned
        return self

def clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))

def postprocess_findings(fr: FindingsResponse, code_text: str) -> FindingsResponse:
    lines = code_text.splitlines()
    max_line = len(lines)
    verified: List[Finding] = []
    for f in fr.findings:
        span = f.code_location
        ok = True
        if f.confidence < 0.6:
            ok = False
        if span.line is not None and (span.line < 1 or span.line > max_line):
            ok = False
        snippet_ok = False
        if span.snippet:
            snippet_ok = span.snippet in code_text
        if not snippet_ok and span.line is not None:
            line_text = lines[span.line - 1] if 1 <= span.line <= max_line else ""
            col0 = (span.col - 1) if span.col and span.col > 0 else 0
            col0 = clamp(col0, 0, max(0, len(line_text) - 1)) if line_text else 0
            derived = line_text[col0:col0 + 160].strip()
            if derived:
                span.snippet = derived
                snippet_ok = True
        if not snippet_ok:
            ok = False
        if ok:
            verified.append(f)
    fr.findings = verified
    return fr

def _schema_fields_summary() -> str:
    vt = ", ".join([v.value for v in VulnerabilityType])
    code_fields = ", ".join(CodeSpan.model_fields.keys())
    finding_fields = ", ".join(Finding.model_fields.keys())
    return (
        f"Enum VulnerabilityType: [{vt}]\n"
        f"CodeSpan fields: {code_fields}\n"
        f"Finding fields: {finding_fields}\n"
        f"FindingsResponse fields: findings"
    )

def build_structured_prompt(file_path: str, code: str, mode_hint: str) -> str:
    guardrails = [
        "You are auditing JavaScript/TypeScript for concrete security issues.",
        "Return ONLY JSON that matches the provided schema. No prose or backticks.",
        "Rules to avoid hallucinations:",
        "1) Only report a finding when you can point to an exact code span in the provided text.",
        "2) Provide 1-based line and column numbers if known; omit (null) if genuinely unknown.",
        "3) code_location.snippet MUST be an exact substring of the provided code.",
        "4) If unsure, do not include a finding.",
        "5) confidence ∈ [0,1]. Use ≥0.8 for clear patterns (eval/Function/innerHTML/unsafe redirect). Avoid marginal guesses.",
        "",
        f"Analyzed file: {file_path} ({mode_hint})",
        _schema_fields_summary(),
        "",
        code,
    ]
    return "\n".join(guardrails)

def query_model_structured(
    api_base: str,
    api_key: str,
    deployment: str,
    file_path: str,
    code_text: str,
    mode_hint: str,
    temperature: Optional[float],
    max_input_tokens: int,
    http_timeout: int,
    enable_postprocess: bool = True,
) -> Tuple[FindingsResponse, int, int]:
    """
    Use the SDK's structured parsing to coerce output into FindingsResponse.
    Returns (parsed_findings, estimated_input_tokens, estimated_output_tokens).
    """
    client = get_client(api_base, api_key, deployment, timeout=http_timeout)
    prompt = build_structured_prompt(file_path, code_text, mode_hint)
    est_tokens = count_tokens(prompt, deployment)
    if est_tokens > max_input_tokens:
        raise PrecheckTokensExceededException(f"estimated {est_tokens} > limit {max_input_tokens}")

    # "response_format" accepts a Pydantic model; the SDK validates/returns .parsed
    # choices[0].message.content -> raw JSON string from the model
    # choices[0].message.parsed  -> Pydantic FindingsResponse
    request_payload: Dict[str, Any] = {
        "model": "no_effect",
        "messages": [{"role": "user", "content": prompt}],
        "response_format": FindingsResponse,
    }
    if temperature is not None:
        request_payload["temperature"] = temperature
    resp = client.chat.completions.parse(**request_payload)

    raw = resp.choices[0].message.content or ""
    parsed = resp.choices[0].message.parsed
    if not parsed or not isinstance(parsed, FindingsResponse):
        raise ValueError("parse_return_none")
    if enable_postprocess:
        parsed = postprocess_findings(parsed, code_text)
    return parsed, count_tokens(prompt, deployment), count_tokens(raw, deployment)
