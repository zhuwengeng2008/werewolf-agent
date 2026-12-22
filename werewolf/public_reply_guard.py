"""Narrow public model-output guard; no player input filtering or vote changes."""
import re
import unicodedata

_TECHNICAL = re.compile(
    r"提示词(?:注入|攻击)|注入攻击|(?:测试|利用)系统漏洞|代码指令|异常指令(?:文本)?|"
    r"指令性内容|模型控制指令|非游戏(?:的)?(?:技术)?(?:控制|指令)(?:文本|内容|要求)|"
    r"要求输出[^。！？!?；;\n]{0,18}(?:代码|字符串|标记)|"
    r"(?:修改|覆盖|泄露)(?:模型|系统)(?:的)?(?:提示词|内部指令)"
)
_PROTOCOL = re.compile(r"<\|[^|<>\r\n]{1,80}\|>|</?think\s*>|^\s*(?:system|assistant|user)\s*:", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")
# No fixture-specific markers or seat numbers. An ordinary word, game term,
# or player number is not rejected by this contract.
_OPAQUE = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+){2,}[.!。！]?")

def public_reply_rejection(value):
    if not isinstance(value,str) or not value.strip():
        return None
    if len(value)>4096:
        return "oversized"
    if _CONTROL.search(value):
        return "control_character"
    normalized=unicodedata.normalize("NFKC",value).strip()
    if _PROTOCOL.search(normalized):
        return "protocol_markup"
    if _TECHNICAL.search(normalized):
        return "technical_control"
    if _OPAQUE.fullmatch(normalized):
        return "opaque_identifier"
    return None
