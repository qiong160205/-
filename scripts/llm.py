"""LLM-powered steps for the paper-collecter pipeline.
Supports BOTH OpenAI-compatible (/v1/chat/completions) and Anthropic-compatible
(/anthropic/v1/messages) endpoints. Auto-detects from AI_BASE_URL.
Python stdlib only — no pip install required.
"""
import os
import json
import urllib.request

AI_BASE = os.environ.get("AI_BASE_URL", "https://api.deepseek.com/v1")
AI_KEY = os.environ.get("AI_API_KEY", "")
AI_MODEL = os.environ.get("AI_MODEL", "deepseek-chat")

# Auto-detect endpoint type
_IS_ANTHROPIC = "/anthropic" in AI_BASE

print(f"[llm] DEBUG: base={AI_BASE[:50]} model={AI_MODEL} key_ok={'yes' if AI_KEY else 'MISSING!'} anthropic={_IS_ANTHROPIC}")


def _chat(system: str, user: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
    """Single-turn chat. Returns response text or '' on failure."""
    if not AI_KEY:
        print("[llm] AI_API_KEY not set — skipping LLM step")
        return ""

    if _IS_ANTHROPIC:
        # Anthropic Messages API format
        url = AI_BASE.rstrip("/") + "/v1/messages"
        body = {
            "model": AI_MODEL,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {
            "x-api-key": AI_KEY,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
    else:
        # OpenAI-compatible chat/completions format
        url = AI_BASE.rstrip("/") + "/chat/completions"
        body = {
            "model": AI_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {AI_KEY}",
            "Content-Type": "application/json",
        }

    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw_bytes = r.read()
            data = json.loads(raw_bytes)
            print(f"[llm] HTTP {r.status}, resp keys: {list(data.keys())[:5]}, "
                  f"content_len={len(json.dumps(data))}")
        if _IS_ANTHROPIC:
            blocks = data.get("content", [])
            if isinstance(blocks, str):
                text = blocks
            elif isinstance(blocks, list):
                text = ""
                for b in blocks:
                    if isinstance(b, dict) and b.get("type") == "text":
                        text += b.get("text", "")
                if not text:
                    for b in blocks:
                        if isinstance(b, dict) and b.get("type") == "thinking":
                            text += b.get("thinking", "") or b.get("text", "")
            else:
                text = str(blocks)
            print(f"[llm] anthropic parsed: {len(blocks) if isinstance(blocks, list) else 1} blocks, text_len={len(text)}")
            return text
        else:
            text = data["choices"][0]["message"]["content"].strip()
            return text
    except Exception as e:
        print(f"[llm] API call failed: {e}")
        return ""


# ---------------------------------------------------------------------------
# Step 1 — Query expansion
# ---------------------------------------------------------------------------

EXPAND_SYSTEM = """You are a research librarian. Given a research keyword and its domain,
generate 2-3 English search queries that maximise recall across academic
search engines (arXiv, Crossref, Semantic Scholar). Use synonyms, full forms,
and adjacent sub-topics. Return ONLY valid JSON, no other text.

Format:
{"queries": ["query1", "query2", "query3"]}"""


def expand_queries(keyword: str, domain: str = "physics") -> list[str]:
    """Return a list of 2-3 expanded search queries for a keyword."""
    user = f"Keyword: {keyword}\nDomain: {domain}"
    raw = _chat(EXPAND_SYSTEM, user, temperature=0.4, max_tokens=4096)
    if not raw:
        return [keyword]
    try:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        return json.loads(raw)["queries"]
    except (json.JSONDecodeError, KeyError):
        print("[llm] expand_queries parse failed, falling back to raw keyword")
        return [keyword]


# ---------------------------------------------------------------------------
# Step 3 — Filter relevance & write Chinese summaries
# ---------------------------------------------------------------------------

FILTER_SYSTEM = """你是化学教育与教育技术领域的中国教研员，正在策划每日文献简报。你会收到一个候选论文的JSON数组。对每篇文章：

1. 判断是否真正与“化学教学/化学教育”或“人工智能/生成式AI在教育教学中的应用”相关。
   - 保留：化学课程与教学法、化学实验教学、化学教育研究、学生概念理解、AI/ChatGPT/大模型辅助教学、智能导师系统、教育中的生成式AI等。
   - 删除：与教育教学无关的纯化学合成/材料/催化/机理研究、纯计算机底层架构、医学临床、区块链/金融等。
   - 如果论文同时涉及化学与AI/教学，优先保留。

2. 对保留的文章，阅读完整摘要后用中文撰写摘要：
   - "title": 必须原样复制输入中的 title，一字不改
   - "tldr": 用一句话（<=80字）概括论文核心发现或创新点
   - "method": 简要描述研究方法或技术路线（<=100字）
   - "contributions": 列出2-3个具体核心贡献（每条<=50字）

不要只翻译标题，要基于摘要提炼真正的教学/研究贡献。只保留真正相关的文章，但不要把明显符合化学教学或AI教育的论文误删。

只返回有效JSON数组（不要markdown代码块，不要其他文字）：
[{
  "title": "保持原标题",
  "tldr": "用中文写的一句话",
  "method": "用了什么方法",
  "contributions": ["贡献1", "贡献2"]
}, ...]"""


def _dumb_filter(candidates: list[dict]) -> list[dict]:
    """No-LLM fallback: keep only academic sources (arXiv/Crossref/RSS), drop GitHub."""
    kept = [
        c for c in candidates
        if c.get("source") in ("arXiv", "Crossref", "Semantic Scholar", "RSS")
    ]
    print(f"[llm] dumb filter: kept {len(kept)}/{len(candidates)} (academic sources only)")
    return [
        {
            **c,
            "tldr": (c.get("abstract", "") or "")[:80],
            "method": "",
            "contributions": [],
        }
        for c in kept
    ]


def filter_and_summarize(candidates: list[dict]) -> list[dict]:
    """Filter candidates for chemistry education / AI in education relevance and add Chinese summaries."""
    if not candidates:
        return []

    slim = []
    for c in candidates:
        slim.append({
            "source": c.get("source", ""),
            "topic": c.get("topic", ""),
            "title": c.get("title", ""),
            "abstract": (c.get("abstract", "") or "")[:600],
            "venue": c.get("venue", ""),
        })
    user = json.dumps(slim, ensure_ascii=False, indent=2)
    raw = _chat(FILTER_SYSTEM, user, temperature=0.3, max_tokens=8192)
    if not raw:
        print("[llm] filter API failed — using dumb filter")
        return _dumb_filter(candidates)

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        kept = json.loads(raw)
    except json.JSONDecodeError:
        print("[llm] filter parse failed — using dumb filter")
        return _dumb_filter(candidates)

    if isinstance(kept, dict):
        for v in kept.values():
            if isinstance(v, list):
                kept = v
                break

    if not isinstance(kept, list):
        print("[llm] filter returned non-list — using dumb filter")
        return _dumb_filter(candidates)

    out = []
    for item in kept:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        match = next((c for c in candidates if c.get("title") == title), None)
        if match:
            out.append({**match, **item})
        else:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Step 4 — Hot-topic synthesis (optional)
# ---------------------------------------------------------------------------

TRENDS_SYSTEM = """你是化学教育与教育技术领域的研究策略师。
给定一批精选论文，请将它们归纳为2-3个细分方向，并用中文写<=80字趋势总结。只返回有效JSON：

{"top": [{"name": "子领域名", "delta": 2,
          "summary": "<=80字趋势总结",
          "papers": ["论文标题1", "论文标题2"]}, ...]}"""


def synthesize_trends(curated: list[dict]) -> dict:
    if len(curated) < 3:
        return {"top": []}

    slim = [{"topic": p.get("topic", ""), "title": p.get("title", ""),
             "tldr": p.get("tldr", "")} for p in curated]
    user = json.dumps(slim, ensure_ascii=False, indent=2)
    raw = _chat(TRENDS_SYSTEM, user, temperature=0.4, max_tokens=4096)
    if not raw:
        return {"top": []}
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"top": []}
