"""Public literature search. Only an explicit query goes to the five APIs."""

from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ALL_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from html import unescape
import json
import logging
import re
from threading import Lock, local
from time import monotonic, perf_counter, sleep
from unicodedata import normalize as unicode_normalize
from urllib.parse import quote
from xml.etree import ElementTree

import requests

from arxiv_import import arxiv_id, InvalidReference
from model_reports import JOURNAL_IDS, REPORTS, SPECIALIZED, is_advertisement, model_query, report_metadata
from search_spelling import spelling

log = logging.getLogger(__name__)
LIMIT = 20
AGENT = "ScienceHelpy/1.0 (https://github.com/switchblxdee/ScienceHelpy)"
SITES = {
    "arXiv": "https://arxiv.org/search/?searchtype=all&query=",
    "OpenAlex": "https://openalex.org/works?search=",
    "Crossref": "https://search.crossref.org/?q=",
    "Semantic Scholar": "https://www.semanticscholar.org/search?q=",
    "PubMed": "https://pubmed.ncbi.nlm.nih.gov/?term=",
}


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    authors: str = ""
    year: int | None = None
    citations: int | None = None
    doi: str = ""
    arxiv: str = ""
    abstract: str = ""
    sources: tuple[str, ...] = ()
    pdfs: tuple[str, ...] = ()
    file: str = ""
    report_hint: bool = False
    report: bool = False
    original: bool = False
    organization: str = ""

    @property
    def official_report(self):
        return self.arxiv in SPECIALIZED or (self.arxiv in REPORTS and REPORTS[self.arxiv].is_report)


def clean(value, size=400):
    if not isinstance(value, str):
        return ""
    return " ".join(unescape(re.sub(r"<[^>]{1,256}>", " ", value)).split())[:size]


def names(items):
    return ", ".join(filter(None, (clean(item, 100) for item in items)))[:350]


def arxiv_ref(value):
    if not isinstance(value, str):
        return ""
    # OpenAlex sometimes provides only the DataCite DOI for an arXiv preprint.
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/)?10\.48550/arxiv\.", "", value.strip(), flags=re.I)
    try:
        return arxiv_id(value)
    except InvalidReference:
        return ""


def hit(title, url="", *, authors="", year=None, citations=None, doi="", arxiv="", abstract="", pdfs=(),
        kind="", note="", organization=""):
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", clean(doi).lower())
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        doi = ""
    pdfs = tuple(dict.fromkeys(u for u in pdfs if isinstance(u, str) and len(u) <= 2048 and u.startswith("https://")))
    identifier = (arxiv_ref(arxiv) or arxiv_ref(doi) or JOURNAL_IDS.get(doi)
                  or next((ref for u in pdfs if (ref := arxiv_ref(u))), ""))
    if identifier:
        identifier = re.sub(r"v\d+$", "", identifier)
        url = "https://arxiv.org/abs/" + identifier
    elif doi:
        url = "https://doi.org/" + quote(doi, safe="/:")
    title = clean(title)
    if not title or not url or is_advertisement(title):
        return None
    return Hit(title, url, clean(authors, 350), int(year) if re.fullmatch(r"[12]\d{3}", str(year)) else None,
               citations if type(citations) is int and citations >= 0 else None,
               doi, identifier, clean(abstract, 1800), pdfs=pdfs,
               report_hint=report_metadata(title, clean(abstract), kind=clean(kind), note=clean(note)),
               organization=clean(organization, 250))


_http = local()


def fetch(url, params, *, xml=False):
    # Fixed endpoints only. Do not follow redirects or fetch URLs supplied by a paper.
    if not hasattr(_http, "session"):
        _http.session = requests.Session()
    _http.session.cookies.clear()
    with _http.session.get(url, params=params, headers={"User-Agent": AGENT}, timeout=(2.5, 3.5),
                           allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            raise requests.HTTPError(response=response)
        body = bytearray()
        for block in response.iter_content(65536):
            body.extend(block)
            if len(body) > 4 * 1024 * 1024:
                raise ValueError("Oversized response")
    if xml:
        if b"<!DOCTYPE" in body.upper():
            raise ValueError("Unexpected DTD")
        return ElementTree.fromstring(body)
    return json.loads(body)


def arxiv(query):
    ref = arxiv_ref(query)
    params = {"max_results": LIMIT, "sortBy": "relevance"}
    if ref:
        params["id_list"] = ref
    elif query == "GLM":
        params["search_query"] = ('(ti:"GLM" OR ti:"ChatGLM") AND '
                                  '(cat:cs.CL OR cat:cs.AI OR cat:cs.LG OR cat:cs.SD OR cat:cs.CV)')
    else:
        words = re.findall(r"[\w]+(?:\.\d+)*", query)
        phrase = " ".join(words)
        terms = " AND ".join(f'all:"{word}"' for word in words)
        params["search_query"] = f'ti:"{phrase}" OR ({terms})' if len(words) > 1 else terms
    root = fetch("https://export.arxiv.org/api/query", params, xml=True)
    if root.tag != "{http://www.w3.org/2005/Atom}feed":
        raise ValueError("Invalid Atom feed")
    for item in root.findall("{*}entry"):
        identifier = arxiv_ref(item.findtext("{*}id"))
        if not identifier:
            raise ValueError("arXiv error entry")
        yield hit(item.findtext("{*}title"), arxiv=identifier, doi=item.findtext("{*}doi"),
                  note=item.findtext("{*}comment"), kind="report" if item.findtext("{*}report_no") or item.findtext("{*}report-no") else "",
                  organization=names(a.text for a in item.findall("{*}author/{*}affiliation")[:4]),
                  year=(item.findtext("{*}published") or "")[:4], abstract=item.findtext("{*}summary"),
                  authors=names(a.text for a in item.findall("{*}author/{*}name")[:6]))


def openalex(query, *, focused=False):
    query, reports = model_query(query)
    params = {
        "per_page": LIMIT,
        "filter": "type:article|preprint|report|review|conference-paper|book-chapter|dissertation|data-paper|software-paper",
        "select": "id,doi,title,type,authorships,publication_year,cited_by_count,primary_location,best_oa_location",
    }
    if focused and reports:
        # A family acronym can have thousands of unrelated namesakes. Fetch the
        # verified works together, even if they fell outside the first page.
        params["filter"] = "doi:" + "|".join("10.48550/arXiv." + ref for ref in reports)
        params["per_page"] = len(reports)
    elif focused:
        # Only words and decimal versions go into the Boolean filter expression.
        subject = " ".join(re.findall(r"[^\W_]+(?:\.\d+)*", query))
        if not subject:
            return
        params["filter"] += f',title.search:"{subject}" AND ("technical report" OR "tech report" OR "технический отчёт")'
        params["per_page"] = 5
    elif query == "GLM":
        params["filter"] += (',title.search:"ChatGLM" OR ("GLM" AND '
                             '("language model" OR "language models" OR "LLM" OR "foundation models"))')
    elif reports:
        # Only the canonical names from the report index enter a filter expression.
        params["filter"] += ",title.search:" + query
        params["sort"] = "cited_by_count:desc"
    else:
        params["search"] = query
    rows = fetch("https://api.openalex.org/works", params)["results"]
    for row in rows:
        key = str(row.get("id")).rsplit("/", 1)[-1]
        url = "https://openalex.org/" + key if re.fullmatch(r"W\d+", key) else ""
        location = row.get("primary_location") or {}
        best = row.get("best_oa_location") or {}
        institutions = (i.get("display_name") for a in (row.get("authorships") or [])[:3]
                        for i in (a.get("institutions") or [])[:2])
        yield hit(row.get("title"), url, kind=row.get("type"), organization=names(institutions),
                  pdfs=(best.get("pdf_url"), location.get("pdf_url") if location.get("is_oa") else None),
                  year=row.get("publication_year"), doi=row.get("doi"),
                  citations=row.get("cited_by_count"), arxiv=arxiv_ref(location.get("landing_page_url")) or best.get("landing_page_url"),
                  authors=names((a.get("author") or {}).get("display_name") for a in (row.get("authorships") or [])[:6]))


def report_search(query):
    return openalex(query, focused=True)


def crossref(query):
    rows = fetch("https://api.crossref.org/works", {
        "query.bibliographic": query, "rows": LIMIT,
        "filter": "type:journal-article,type:proceedings-article,type:posted-content,type:report",
        "select": "title,author,DOI,issued,is-referenced-by-count,type,publisher",
    })["message"]["items"]
    for row in rows:
        dates = (row.get("issued") or {}).get("date-parts") or [[]]
        kind = row.get("type")
        publisher = clean(row.get("publisher")) if kind == "report" else ""
        # An uncited deposit in a general repository can also be classified as
        # "report". Require evidence from the issuing body or the title here.
        if (kind == "report" and not row.get("is-referenced-by-count")
                and not matches_subject(search_terms(query), search_terms(publisher))
                and not re.search(r"\b(?:university|research institute|laborator(?:y|ies)|department|agency|"
                                  r"institute|commission|council|government|bureau|ministry)\b", publisher, re.I)):
            kind = ""
        yield hit((row.get("title") or [""])[0], doi=row.get("DOI"),
                  kind=kind, organization=publisher,
                  year=(dates[0] or [None])[0], citations=row.get("is-referenced-by-count"),
                  authors=names(a.get("name") or " ".join((a.get("given", ""), a.get("family", "")))
                                for a in (row.get("author") or [])[:6]))


def scholar(query):
    data = fetch("https://api.semanticscholar.org/graph/v1/paper/search", {
        "query": query, "limit": LIMIT, "fields": "title,abstract,authors,year,citationCount,externalIds,openAccessPdf,publicationTypes",
    })
    if data.get("total") == 0:
        return
    for row in data["data"]:
        ids = row.get("externalIds") or {}
        key = row.get("paperId")
        url = f"https://www.semanticscholar.org/paper/{key}" if re.fullmatch(r"[a-f0-9]{40}", str(key)) else ""
        yield hit(row.get("title"), url, doi=ids.get("DOI"), arxiv=ids.get("ArXiv"),
                  kind="report" if "Report" in (row.get("publicationTypes") or []) else "",
                  pdfs=((row.get("openAccessPdf") or {}).get("url"),),
                  year=row.get("year"), citations=row.get("citationCount"), abstract=row.get("abstract"),
                  authors=names(a.get("name") for a in (row.get("authors") or [])[:6]))


def pubmed(query):
    data = fetch("https://www.ebi.ac.uk/europepmc/webservices/rest/search", {
        "query": f"({query}) AND SRC:MED", "pageSize": LIMIT, "format": "json", "resultType": "lite",
    })
    for row in data["resultList"]["result"]:
        pmid = str(row.get("pmid") or row.get("id"))
        if pmid.isdigit() and row.get("source") == "MED":
            pmc = str(row.get("pmcid", ""))
            pdfs = ()
            if row.get("isOpenAccess") == "Y" and row.get("hasPDF") == "Y" and re.fullmatch(r"PMC[0-9]+", pmc):
                pdfs = (f"https://europepmc.org/articles/{pmc}?pdf=render",)
            yield hit(row.get("title"), f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", doi=row.get("doi"),
                      pdfs=pdfs, kind=row.get("pubType"), year=row.get("pubYear"), citations=row.get("citedByCount"), authors=row.get("authorString"))


PROVIDERS = {"arXiv": arxiv, "OpenAlex": openalex, "Crossref": crossref,
             "Semantic Scholar": scholar, "PubMed": pubmed}


# Follow-up queries use the same provider queue and rate limit as the main query.
SUPPLEMENTS = {openalex: report_search}


def normalize(text):
    text = unicode_normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not 0x300 <= ord(c) <= 0x36f)))


def title_key(text):
    return normalize(text).replace(" ", "")


def first_author(authors):
    # "Ashish Vaswani et al.", "Vaswani A" and "Vaswani, Ashish" share a family name.
    name = authors.split(",")[0].strip().rstrip(".")
    words = normalize(name).removesuffix(" et al").split()
    if not words:
        return ""
    if len(words) > 1 and (len(words[-1]) == 1 or
                           (len(words[-1]) <= 3 and name.endswith(words[-1].upper()))):
        return words[-2]
    return words[-1]


def same_edition(a, b):
    """Match preprints to publications without conflating unrelated namesakes."""
    if a.arxiv and b.arxiv and a.arxiv != b.arxiv:
        return False
    if a.year and b.year and abs(a.year - b.year) > 2:
        return False
    if a.authors and b.authors:
        return first_author(a.authors) == first_author(b.authors)
    return bool(a.year and a.year == b.year and len(title_key(a.title)) >= 17
                and not (a.doi and b.doi and a.doi != b.doi))


def search_terms(text):
    """Match version punctuation and spacing without conflating V4, V4.1 and V40."""
    text = unicode_normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=[a-z])([vr])(?=\s*\d)", r" \1", text)
    return re.findall(r"[^\W\d_]+|\d+(?:\.\d+)*", text)


def matches_subject(terms, words):
    """Match content words, including the requested version as a whole token."""
    if not terms:
        return False
    if not set(terms).issubset(words):
        return False
    # Keep version markers and numbers adjacent (e.g. V3 and 4 GPUs != V4).
    for i, term in enumerate(terms[1:], 1):
        if term[0].isdigit() and terms[i - 1] in {"v", "r"}:
            if not any(words[n - 1] == terms[i - 1] and word == term for n, word in enumerate(words) if n):
                return False
    return True


# Only the bare family name implies LLMs. Explicit queries like "GLM regression"
# and "GLM-TTS" retain their own meaning and use the normal search path.
_GLM_MODEL = re.compile(
    r"\b(?:chatglm|webglm|glm[\s\-‐‑–]*(?:\d|tts\b|ocr\b|voice\b|edge\b|z1\b)|"
    r"zhipu|llms?\b|(?:large|general) language model|языков\w+ модел)", re.I)


def relevance(query, terms, report_ids, paper):
    if paper.arxiv and paper.arxiv == re.sub(r"v\d+$", "", arxiv_ref(query)):
        return 6
    if paper.doi and query.casefold().removeprefix("https://doi.org/") == paper.doi:
        return 6
    if paper.arxiv in report_ids:
        return 5
    if query == "GLM":
        if re.search(r"geostationary lightning mapper|generali[sz]ed linear models?", paper.title, re.I):
            return 0
        if not _GLM_MODEL.search(paper.title + " " + paper.abstract):
            return 0
        if re.search(r"\b(?:chat|web)glm", paper.title, re.I):
            return 2
    title = search_terms(paper.title)
    if not terms:
        return 0
    author = title_key(paper.authors.split(",")[0])
    family = terms[0]
    direct = matches_subject(terms, title)
    if direct and len(terms) == 2 and terms[0].isalpha() and terms[1][0].isdigit():
        # Tokenisation alone makes Phi(3), Phi^3 and Phi-3 indistinguishable.
        # Keep loose mathematical matches in the tail for model-like queries.
        compact = re.escape(terms[0]) + r"[\s\-‐‑–—]*" + re.escape(terms[1])
        if (re.fullmatch(compact, query, re.I)
                and not re.search(r"\b" + compact + r"\b(?!\.\d|[-‐‑]\w\b)", paper.title, re.I)):
            return 1
    if direct and paper.official_report:
        return 5
    # A model team can introduce its model without using "technical report".
    # Require the requested model at the start of the title and in the byline.
    if (title[:len(terms)] == terms and len(family) >= 3
            and (len(terms) == 1 or any(term[0].isdigit() for term in terms))):
        subject = "".join(terms)
        if author in {family + "ai", family + "team", family + "research", "team" + family,
                      subject + "team", "team" + subject}:
            return 4
    if len(terms) > 1 and terms == title and not report_ids:
        return 3
    if direct or matches_subject(terms, search_terms(paper.authors)):
        return 2
    if paper.report_hint or paper.official_report:
        if matches_subject(terms, title + search_terms(paper.organization + " " + paper.authors)):
            return 2
        if report_metadata("", paper.abstract) and matches_subject(terms, search_terms(paper.abstract[:300])):
            return 2
    if matches_subject(terms, search_terms(paper.abstract)):
        return 1
    if report_ids:
        return 0
    return int(bool(set(terms).intersection(title)))


def topic_words(text, query_terms):
    common = {"technical", "report", "model", "models", "with", "using", "from",
              "this", "that", "their", "large", "language", "paper", "study", "based"}
    return {t for t in search_terms(text) if len(t) > 3 and t not in common and t not in query_terms}


def official_papers(identifiers, counts):
    for identifier in identifiers:
        ref = REPORTS[identifier]
        yield hit(ref.title, authors=ref.team, year="20" + identifier[:2], arxiv=identifier,
                  citations=counts.get(identifier))


def combine(query, lists, *, require_match=False):
    """Fuse identifiers transitively, then count each provider once per work."""
    ref = re.sub(r"v\d+$", "", arxiv_ref(query))
    rows = [(source, rank, item) for source, items in lists.items()
            for rank, item in enumerate(items, 1) if not ref or item.arxiv == ref]
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    ids, titles = {}, {}
    for i, (_, _, item) in enumerate(rows):
        for kind, value in (("arxiv", item.arxiv), ("doi", item.doi), ("url", item.url)):
            if value:
                parents[root(i)] = root(ids.setdefault((kind, value), i))
        titles.setdefault(title_key(item.title), []).append(i)
    for title, indices in titles.items():
        if not title:
            continue
        for offset, i in enumerate(indices):
            for j in indices[:offset]:
                if root(i) != root(j) and same_edition(rows[i][2], rows[j][2]):
                    parents[root(i)] = root(j)
                    break

    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(row)
    query, report_ids = model_query(query)
    terms = search_terms(query)
    ranked = []
    report_words = set()
    for group in groups.values():
        papers = [row[2] for row in group]
        sources = {}
        for source, rank, _ in group:
            sources.setdefault(source, rank)

        def first(field):
            return next((v for p in papers if (v := getattr(p, field))), "")

        # The same paper can have different citation counts, never sum them.
        merged = replace(papers[0], authors=max((p.authors for p in papers), key=len),
                         year=first("year") or None, doi=first("doi"), arxiv=first("arxiv"),
                         file=first("file"), sources=tuple(sources),
                         abstract=max((p.abstract for p in papers), key=len),
                         pdfs=tuple(dict.fromkeys(url for p in papers for url in p.pdfs)),
                         citations=max((p.citations for p in papers if p.citations is not None), default=None))
        evidence = [(p, relevance(query, terms, report_ids, p)) for p in papers]
        tier = max(rank for _, rank in evidence)
        if (report_ids or require_match) and not tier:
            continue
        # Decide per edition before fusion: an unrelated report cannot borrow
        # relevance from an article that merely shares its title.
        report = any(rank >= 2 and (p.official_report or p.report_hint or report_metadata(p.title, p.abstract))
                     for p, rank in evidence)
        # Primary is relative to the query. A related product from the same
        # organisation must not displace a verified base-model publication.
        original = merged.arxiv in report_ids or (not report_ids and tier == 4)
        merged = replace(merged, report=report, original=original)
        if original or report:
            report_words.update(topic_words(merged.title, terms))
        score = sum(1 / (60 + rank) for rank in sources.values())
        ranked.append((merged, tier, score))

    def order(row):
        paper, tier, score = row
        citations = paper.citations if paper.citations is not None else -1
        # Use terminology from the reports to break ties in related papers.
        shared = 0 if paper.report else len(report_words & topic_words(paper.title, terms))
        return tier == 6, paper.original, paper.report, tier, citations, shared, score

    return [row[0] for row in sorted(ranked, key=order, reverse=True)]


def publication_order(paper):
    return paper.original, paper.year or 0, paper.citations if paper.citations is not None else -1


def group_titles(results):
    """Order a section by year, then citations, with relevance breaking ties."""
    # Sort before grouping so the visible card represents the newest namesake.
    groups = {}
    for paper in sorted(results, key=publication_order, reverse=True):
        groups.setdefault(title_key(paper.title) or paper.url, []).append(paper)
    return list(groups.values())


class Discovery:
    def __init__(self):
        self.cache = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=len(PROVIDERS), thread_name_prefix="papers")
        self.lock = Lock()
        self.next_request = {}
        self.active = {name: {} for name in PROVIDERS}

    def _reserve(self, source):
        self.next_request[source] = monotonic() + (3.1 if source == "arXiv" else 1.05)

    def _load(self, source, worker, query, previous, deadline):
        delay = 0
        try:
            if previous:
                prior = previous.result(timeout=max(0, deadline - perf_counter()))
                if worker == report_search and prior is None:
                    return None
                with self.lock:
                    if worker == report_search and any(q != query for _, q in self.active[source]):
                        return None
                    cooldown = self.next_request[source] - monotonic()
                if perf_counter() + max(cooldown, 0) >= deadline:
                    return None
                if cooldown > 0:
                    sleep(cooldown)
                with self.lock:
                    self._reserve(source)
            rows = [item for item in worker(query) if item][:LIMIT]
            with self.lock:
                self.cache[source, worker == report_search, query] = (monotonic() + 900, rows)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
            return rows
        except (requests.RequestException, TimeoutError, ValueError, ElementTree.ParseError,
                TypeError, KeyError, AttributeError, IndexError) as error:
            response = getattr(error, "response", None)
            if response is not None and response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                delay = int(retry) if re.fullmatch(r"\d{1,6}", retry) else 30
            log.warning("Search unavailable for %s (%s)", source, type(error).__name__)
            return None
        finally:
            with self.lock:
                if delay:
                    self.next_request[source] = max(self.next_request[source], monotonic() + delay)
                self.active[source].pop((worker, query), None)

    def suggestions(self, query):
        """Use only the reference index and cached public results while typing."""
        query, identifiers = model_query(spelling(query).text)
        now = monotonic()
        candidates = {}
        with self.lock:
            for (name, _, term), (expiry, rows) in self.cache.items():
                if expiry > now and term.casefold() == query.casefold():
                    candidates.setdefault(name, []).extend(rows)
        if identifiers:
            candidates.setdefault("arXiv", []).extend(official_papers(identifiers, {}))
        hits = (r for r in combine(query, candidates) if r.original or r.report)
        return sorted(hits, key=publication_order, reverse=True)[:3]

    def search(self, query, selected=""):
        rows, failed, _ = self.page(query, selected, wait_all=True)
        return rows, failed

    def page(self, query, selected="", *, local=None, follow=False, wait_all=False, exact=False):
        """Return a snapshot. Later reads join active requests and never start more."""

        corrected = spelling(query, exact=exact).text
        require_match = corrected != query
        query, report_ids = model_query(corrected)
        if not selected and arxiv_ref(query):
            selected = "arXiv"
        sources = [selected] if selected else list(PROVIDERS)
        plans = [(name, PROVIDERS[name]) for name in sources]
        if report_ids and ("OpenAlex", openalex) in plans:
            if len(report_ids) > 1 or selected == "OpenAlex":
                plans.insert(0, ("OpenAlex", report_search))
        elif not selected and not re.match(r"^(?:https?://|10\.\d+/)", query):
            plans += [(name, SUPPLEMENTS[worker]) for name, worker in plans if worker in SUPPLEMENTS]
        pending, results = {}, {}
        deadline = perf_counter() + 6
        with self.lock:
            for source, worker in plans:
                key = (worker, query)
                expiry, rows = self.cache.get((source, worker == report_search, query), (0, None))
                if expiry > monotonic():
                    results[source, worker] = rows
                    continue
                jobs = self.active[source]
                if key in jobs:
                    task, expires = jobs[key]
                    if expires > perf_counter():
                        pending[source, worker] = task
                        deadline = min(deadline, expires)
                elif not follow and len(jobs) < 3:
                    # Reserve space for an edited query ahead of background enrichment.
                    if worker == report_search and any(q != query for _, q in jobs):
                        continue
                    if sum(w != report_search for w, _ in jobs) >= 2:
                        continue
                    previous = next(reversed(jobs.values()))[0] if jobs else None
                    if not previous:
                        if monotonic() < self.next_request.get(source, 0):
                            continue
                        self._reserve(source)
                    task = self.pool.submit(self._load, source, worker, query, previous, deadline)
                    pending[source, worker] = task
                    jobs[key] = task, deadline
        # Render the first page promptly, even if an API stalls. Each subsequent
        # snapshot waits for at least one outstanding source or the final deadline.
        include_reports = report_ids and "arXiv" in sources
        initial = 0 if local or include_reports or any(results.values()) else 0.18
        changed = follow and len(pending) < follow
        timeout = max(0, deadline - perf_counter()) if (follow or wait_all) else initial
        if changed:
            timeout = 0
        done, waiting = wait(pending.values(), timeout=timeout,
                             return_when=FIRST_COMPLETED if follow else ALL_COMPLETED)
        for key, task in pending.items():
            if task in done and task.result() is not None:
                results[key] = task.result()
        more = len(waiting) if not wait_all and perf_counter() < deadline else 0
        ordered = {}
        for source in sources:
            worker = PROVIDERS[source]
            base = results.get((source, worker))
            extra = results.get((source, SUPPLEMENTS.get(worker)), [])
            if base is not None or extra:
                # The two searches still count as one vote for each paper.
                additions = [p for p in extra if p.arxiv in report_ids or p.report_hint or p.official_report]
                ordered[source] = (additions + (base or []))[:LIMIT]
        failed = [] if more else [name for name in sources if name not in ordered]
        if include_reports:
            # Build a new list so the provider cache and the actual failure status
            # stay independent of these offline references.
            counts = {}
            if not selected:
                # The same report can be found by a narrower or broader query.
                # Reuse only fresh measurements tied to its exact arXiv ID.
                now = monotonic()
                with self.lock:
                    for expiry, cached in self.cache.values():
                        if expiry <= now:
                            continue
                        for item in cached:
                            if item.arxiv in report_ids and item.citations is not None:
                                counts[item.arxiv] = max(counts.get(item.arxiv, 0), item.citations)
            ordered["arXiv"] = [*ordered.get("arXiv", ()), *official_papers(report_ids, counts)]
        if local:
            ordered.update(local)
        return combine(query, ordered, require_match=require_match), failed, more
