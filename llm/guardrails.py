"""
Fast guardrails — regex keyword check, no LLM calls.
LLM-based guardrails added ~13s latency per query for minimal benefit;
off-topic queries are naturally handled by the RAG returning "no context found".
"""
import re

_HARMFUL = re.compile(
    r"\b(kill|harm|bomb|weapon|exploit|hack|malware|ransomware|"
    r"suicide|murder|illegal drug|child porn|terrorist)\b",
    re.IGNORECASE,
)


def check_input(query: str) -> tuple[bool, str]:
    """Return (is_safe, reason). Blocks only obviously harmful content."""
    if _HARMFUL.search(query):
        return False, "Query contains potentially harmful content."
    if len(query.strip()) < 3:
        return False, "Query is too short."
    return True, ""


def check_output(answer: str) -> tuple[bool, str]:
    """Return (is_safe, reason). Minimal output check."""
    if _HARMFUL.search(answer):
        return False, "Response contains potentially harmful content."
    return True, ""
