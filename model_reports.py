"""Report indicators for any topic and a small offline index of verified publications."""

from dataclasses import dataclass
import re
from unicodedata import normalize as unicode_normalize


@dataclass(frozen=True)
class Reference:
    team: str
    subject: str
    title: str
    aliases: tuple[str, ...] = ()
    is_report: bool = True


# Verified by arXiv identifier, independent of the general report classifier.
# Source for each entry: https://arxiv.org/abs/<key>. No stored citation counts.
REPORTS = {
    "2506.09440": Reference("GigaChat team", "GigaChat",
        "GigaChat Family: Efficient Russian Language Modeling Through Mixture of Experts Architecture",
        ("GigaChat Family", "Sber GigaChat", "GigaChat LLM")),
    "2602.15763": Reference("GLM-5 Team", "GLM 5",
        "GLM-5: from Vibe Coding to Agentic Engineering"),
    "2508.06471": Reference("GLM-4.5 Team", "GLM 4.5",
        "GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models"),
    "2406.12793": Reference("Team GLM", "GLM 4",
        "ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools",
        ("ChatGLM", "ChatGLM 4", "GLM 4 All Tools")),
    "2210.02414": Reference("Aohan Zeng et al.", "GLM 130B",
        "GLM-130B: An Open Bilingual Pre-trained Model", is_report=False),
    "2103.10360": Reference("Zhengxiao Du et al.", "GLM pretraining",
        "GLM: General Language Model Pretraining with Autoregressive Blank Infilling",
        ("GLM 2021", "GLM blank infilling"), is_report=False),
    "2512.14291": Reference("Jiayan Cui et al.", "GLM TTS", "GLM-TTS Technical Report"),
    "2603.10910": Reference("Shuaiqi Duan et al.", "GLM OCR", "GLM-OCR Technical Report"),
    "2607.10387": Reference("Aleksandr Kutsakov et al.", "GigaChat Audio",
        "GigaChat Audio: Time-aware Large Audio Language Model", is_report=False),
    "2606.19348": Reference("DeepSeek-AI", "DeepSeek V4",
        "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence",
        ("DeepSeek 4", "DeepSeek V4 Pro", "DeepSeek V4 Flash")),
    "2609.19969": Reference("DeepSeek-AI", "DeepSeek V4.1",
        "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression", ("DeepSeek V4.1 Flash",)),
    "2512.02556": Reference("DeepSeek-AI", "DeepSeek V3.2",
        "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"),
    "2501.12948": Reference("DeepSeek-AI", "DeepSeek R1",
        "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"),
    "2412.19437": Reference("DeepSeek-AI", "DeepSeek V3", "DeepSeek-V3 Technical Report", ("DeepSeek 3",)),
    "2405.04434": Reference("DeepSeek-AI", "DeepSeek V2",
        "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", ("DeepSeek 2",)),
    "2401.02954": Reference("DeepSeek-AI", "DeepSeek LLM",
        "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism"),
    "2512.20856": Reference("NVIDIA", "Nemotron 3", "NVIDIA Nemotron 3: Efficient and Open Intelligence"),
    "2512.20848": Reference("NVIDIA", "Nemotron 3 Nano",
        "Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning"),
    "2604.12374": Reference("NVIDIA", "Nemotron 3 Super",
        "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning"),
    "2303.08774": Reference("OpenAI", "GPT 4", "GPT-4 Technical Report"),
    "2505.09388": Reference("An Yang et al.", "Qwen 3", "Qwen3 Technical Report"),
    "2412.15115": Reference("Qwen", "Qwen 2.5", "Qwen2.5 Technical Report"),
}

SPECIALIZED = frozenset({"2401.14196", "2406.11931", "2403.05525", "2412.10302", "2510.18234", "2504.21801"})
JOURNAL_IDS = {
    "10.1038/s41586-025-09422-z": "2501.12948",
    "10.18653/v1/2025.acl-demo.10": "2506.09440",
    "10.18653/v1/2022.acl-long.26": "2103.10360",
}

# Treat a reference to someone else's report differently from the report itself.
_REPORT = re.compile(
    r"\b(?:tech(?:nical)?\.?[\s-]*(?:reports?|rep\.?)|technical white paper|"
    r"тех(?:ническ(?:ий|ого|ом|ие))?[\s-]*(?:отч[её]т[аы]?|репорт[аы]?))\b", re.I)
_SECONDARY = re.compile(
    r"\b(?:review|critique|commentary|comments?|response|reply|erratum|reproduction|summary|"
    r"survey|обзор|комментарий|анализ|критика|рецензия)\s+(?:of|on|to|на|к)?\s*", re.I)
_SPAM = re.compile(
    r"\b(?:exam dumps?|braindumps?|exam questions and answers|pass .+ on (?:the )?first (?:try|attempt))\b", re.I)
# Promotional copy and exam material together distinguish ads from studies of exams.
_PROMO = re.compile(r"\b(?:updated|latest|real practice|pass|prepare|with pdf|certified|certification)\b", re.I)
_EXAM = re.compile(r"\b(?:exam (?:guide|questions?)|practice (?:tests?|questions?)|exam\b.{0,65}\bdumps?)\b", re.I)



def report_metadata(title, abstract="", *, kind="", note=""):
    """Detect self-identification even for preprints with individual authors."""
    match = _REPORT.search(title)
    if match and _SECONDARY.search(title[:match.start()]):
        return False
    if match or kind.casefold() in {"report", "technical report", "techreport"} or _REPORT.search(note):
        return True
    return bool(re.search(r"\b(?:this|the present|in this|в данном|в этом|настоящий)\s+(?:technical report|техническ\w* отч[её]т\w*)\b",
                          abstract[:400], re.I))


def is_advertisement(title):
    return bool(_SPAM.search(title) or (_PROMO.search(title) and _EXAM.search(title)))


def _key(text):
    return re.sub(r"[\s_,:\-‐‑–—]+", "", text.casefold()).strip(".!?")


_ALIASES = {}
for _identifier, _ref in REPORTS.items():
    for _alias in (_ref.subject, _ref.title, *_ref.aliases, _ref.team + " " + _ref.subject):
        _ALIASES[_key(_alias)] = (_ref.subject, (_identifier,))
for _family, _org in (("DeepSeek", "DeepSeek-AI"), ("NVIDIA", "NVIDIA"), ("Nemotron", "NVIDIA"), ("OpenAI", "OpenAI")):
    _ALIASES[_key(_family)] = (_family, tuple(i for i, r in REPORTS.items() if r.team == _org))
# The unqualified name denotes the language models. OCR and TTS are separate products.
_ALIASES["glm"] = ("GLM", ("2602.15763", "2508.06471", "2406.12793", "2210.02414", "2103.10360"))
for _alias in ("GLM LLM", "LLM GLM", "GLM language model", "GLM large language model", "GLM языковая модель",
               "Zhipu GLM", "Zhipu AI GLM", "Z.ai GLM"):
    _ALIASES[_key(_alias)] = _ALIASES["glm"]
_ALIASES["deepseekai"] = _ALIASES["deepseek"]
_ALIASES["nvidianemotron"] = _ALIASES["nemotron"]
_ALIASES["qwen"] = ("Qwen", ("2505.09388", "2412.15115"))


def model_query(text: str) -> tuple[str, tuple[str, ...]]:
    """Resolve report intent and model aliases without dropping topical qualifiers."""
    original = text
    text = unicode_normalize("NFKC", text).strip(' \t"«»“”')
    text = re.sub(r"(?i)\bгига[\s-]?чат(?=\b|\d)", "GigaChat", text)
    text = re.sub(r"(?i)\bглм(?=\b|\d)", "GLM", text)
    text = re.sub(r"(?i)\bдип[\s-]?сик", "DeepSeek", text)
    text = re.sub(r"(?i)(?<![а-яё])в(?=\s*\d)", "V", text)
    text = re.sub(r"(?i)\bнвидиа\b", "NVIDIA", text)
    text = re.sub(r"(?i)\bdeep[\s-]*seek[\s-]+ai[\s-]+(?=[vr]\s*\d)", "DeepSeek ", text)
    direct = _ALIASES.get(_key(text))
    if direct:
        return direct
    cleaned = _REPORT.sub(" ", text)
    words = re.sub(r"(?i)\b(?:official|reports?|официальный|отч[её]т)\b", " ", cleaned)
    alias = _ALIASES.get(_key(words))
    if alias:
        return alias
    if text != cleaned:
        cleaned = re.sub(r"(?i)^\s*(?:official|официальный|про|по|о|on|for)\s+", "", cleaned)
    return " ".join(cleaned.strip(' :–—-«»"').split()) or original, ()
