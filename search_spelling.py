"""Conservative, offline spelling for scientific searches. No private paper text."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
import re

from rapidfuzz import process
from rapidfuzz.distance import OSA
from spellchecker import SpellChecker

from model_reports import REPORTS


@dataclass(frozen=True)
class Spelling:
    text: str
    suggestion: str = ""


# Names keep their official spelling. The same edit rules apply to all of them.
_NAMES = {ref.subject.split()[0] for ref in REPORTS.values()}
_NAMES.update(("NVIDIA", "OpenAI", "AlphaFold", "ChatGPT", "PyTorch", "TensorFlow",
               "Anthropic", "Gemini", "Mistral", "Llama", "BERT", "CRISPR", "Jupyter"))
_NAMES = {name.casefold(): name for name in _NAMES}
_NAMES.update({"немотрон": "Nemotron", "нвидиа": "NVIDIA", "дипсик": "DeepSeek"})

# Frequent scientific combinations disambiguate e.g. "machine learing" vs "leaving".
_PHRASES = """
machine learning, deep learning, reinforcement learning, transfer learning,
supervised learning, unsupervised learning, federated learning, neural network,
neural networks, graph neural, graph theory, natural language processing,
large language models, language model, computer vision, self attention,
artificial intelligence, generative adversarial networks, diffusion models,
quantum computing, quantum mechanics, quantum physics, quantum entanglement,
quantum field theory, dark matter, black holes, statistical analysis,
climate change, molecular biology, gene expression, protein folding,
машинное обучение, машинного обучения, глубокое обучение, нейронные сети,
нейронная сеть, искусственный интеллект, нейронных сетей, большие языковые модели,
обработка естественного языка, компьютерное зрение, квантовая физика,
квантовая механика, теория графов, анализ данных, изменение климата
"""
_PAIRS = {pair for line in _PHRASES.split(",") for pair in pairwise(line.split())}
_TERMS = {word for pair in _PAIRS for word in pair}
_TERMS.update("""
transformer transformers convolutional recurrent embeddings embedding multimodal
tokenization distillation optimization optimisation perceptron pretraining
retrieval generative augmented reasoning algorithms algorithm cybersecurity
astrophysics astronomy chemistry photonics genomics epigenetics neuroscience
technical report нейросеть нейросети нейросетей трансформер трансформеры
алгоритм алгоритмы алгоритмов биология астрономия астрофизика химия математика
техрепорт техотчёт технический отчёт
""".split())
# Preserve identifiers, URLs, quoted literals, Boolean syntax and version numbers.
_LITERAL = re.compile(r'[/@:"«»“”*\\]|\b(?:AND|OR|NOT)\b')
_TOKEN = re.compile(r"[^\W\d_]+?(?=[vrв]\d|[\W\d_]|$)", re.I)


@lru_cache(maxsize=2)
def _dictionary(language):
    frequencies = SpellChecker(language=language).word_frequency.dictionary
    for term in sorted(_TERMS | _NAMES.keys()):
        if term.isascii() == (language == "en"):
            frequencies.setdefault(term, 0)
    return frequencies


@lru_cache(maxsize=2048)
def _candidates(word):
    # OSA is restricted Damerau-Levenshtein: a swap of neighbours costs one.
    if not 4 <= len(word) <= 32 or not re.fullmatch(r"[a-z]+|[а-яё]+", word):
        return ()
    words = _dictionary("en" if word.isascii() else "ru")
    if word in words:
        return ()
    limit = 2 if len(word) >= 8 else 1
    choices = words.keys() if len(word) >= 5 else sorted(_NAMES)
    matches = process.extract_iter(word, choices, scorer=OSA.distance, score_cutoff=limit)
    options = [(term, distance, words[term]) for term, distance, _ in matches
               if term.isalpha() and (distance == 1 or term in _NAMES or term in _TERMS)]
    nearest = min((d for _, d, _ in options), default=0)
    return tuple(option for option in options if option[1] == nearest)


def _choice(original, options, before, after):
    def score(item):
        term, _, frequency = item
        context = any((other, term) in _PAIRS for other in before) or any(
            (term, other) in _PAIRS for other in after)
        return context, term in _NAMES, term in _TERMS, frequency

    ordered = sorted(options, key=score, reverse=True)
    term, distance, frequency = ordered[0]
    context, name, topic, _ = score(ordered[0])
    if not name and (original.isupper() or not (original.islower() or original.istitle())):
        return original, False
    if not name and not context and len(original) < 6 and not topic:
        return original, False
    # Do not "correct" Russian case endings missing from a frequency list.
    lower = original.casefold()
    if not name and not original.isascii() and lower[-1] != lower[-2]:
        if (lower[:-1] == term or term[:-1] == lower or lower[:-1] == term[:-1]
                or (distance == 2 and lower[:-2] == term[:-2])):
            return original, False
    if len(ordered) > 1:
        second = score(ordered[1])
        if second[:3] == (context, name, topic) and frequency < 8 * max(1, second[3]):
            return _NAMES.get(term, term), False
    # A single changed letter can easily be a valid surname or a new product.
    swapped = len(term) == len(lower) and sorted(term) == sorted(lower)
    likely_typo = swapped or (len(term) != len(lower) and term[0] == lower[0])
    common = frequency >= 100 and original.islower() and likely_typo
    confident = context or (distance == 1 and (name or topic or common))
    return _NAMES.get(term, term), confident


def spelling(query: str, *, exact=False) -> Spelling:
    if exact or len(query) > 160 or _LITERAL.search(query):
        return Spelling(query)
    tokens = list(_TOKEN.finditer(query))
    words = [token[0].casefold() for token in tokens]
    options = [_candidates(word) for word in words]
    neighbours = [{word} | {term for term, _, _ in choices} for word, choices in zip(words, options)]
    corrected, suggested = [], []
    offset = 0
    for i, token in enumerate(tokens):
        original = token[0]
        if words[i] in _NAMES and not original.isascii():
            replacement, confident = _NAMES[words[i]], True
        elif options[i]:
            replacement, confident = _choice(original, options[i], neighbours[i - 1] if i else (),
                                              neighbours[i + 1] if i + 1 < len(tokens) else ())
        else:
            continue
        separator = query[offset:token.start()]
        corrected.extend((separator, replacement if confident else original))
        suggested.extend((separator, replacement))
        offset = token.end()
    text = "".join(corrected) + query[offset:]
    hint = "".join(suggested) + query[offset:]
    if len(text) > 160:
        return Spelling(query)
    return Spelling(text, hint if text != hint and len(hint) <= 160 else "")
