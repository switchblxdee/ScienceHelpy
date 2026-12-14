"""Resolve and import public full texts for papers returned by discovery."""

from hashlib import sha256
from ipaddress import ip_address
import re
import socket
from time import monotonic
from urllib.parse import quote, urljoin, urlsplit

import requests
import urllib3

from arxiv_import import ArxivNotFound, save_arxiv_paper
from discovery import AGENT, fetch
from library import InvalidPDF, MAX_PDF_BYTES


class NoFullText(Exception):
    pass


def filename(paper):
    key = paper.doi or paper.url
    return "oa-" + sha256(key.encode()).hexdigest()[:32] + ".pdf"


def _target(url):
    """Pin each HTTPS request (including redirects) to a verified public address."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (len(url) > 4096 or parts.scheme != "https" or parts.username is not None
            or parts.port not in (443, None) or not re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,63}", host)
            or "\\" in url or any(ord(c) < 32 for c in url)):
        raise ValueError("Invalid full text location")
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ips = [ip_address(row[4][0]) for row in addresses]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in ips):
        raise ValueError("Expected public addresses")
    target = parts.path or "/"
    if target.startswith("//"):
        raise ValueError("Invalid request target")
    if parts.query:
        target += "?" + parts.query
    return host, str(min(ips, key=lambda ip: ip.version)), target


def download(url):
    deadline = monotonic() + 20
    for _ in range(4):
        host, address, path = _target(url)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        with urllib3.HTTPSConnectionPool(address, port=443, server_hostname=host, assert_hostname=host,
                                         cert_reqs="CERT_REQUIRED", ca_certs=requests.certs.where()) as pool:
            headers = {"Host": host, "User-Agent": AGENT, "Accept": "application/pdf", "Accept-Encoding": "identity"}
            with pool.urlopen("GET", path, headers=headers, redirect=False, retries=False, preload_content=False,
                              timeout=urllib3.Timeout(connect=4, read=9, total=remaining)) as response:
                if response.status in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status != 200:
                    raise NoFullText
                if int(response.headers.get("Content-Length", 0)) > MAX_PDF_BYTES:
                    raise InvalidPDF("Размер PDF не должен превышать 25 МБ.")
                body = bytearray()
                for block in response.stream(65536, decode_content=False):
                    if monotonic() >= deadline:
                        raise TimeoutError
                    body.extend(block)
                    if len(body) >= 5 and not body.startswith(b"%PDF-"):
                        raise NoFullText
                    if len(body) > MAX_PDF_BYTES:
                        raise InvalidPDF("Размер PDF не должен превышать 25 МБ.")
                if not body.startswith(b"%PDF-"):
                    raise NoFullText
                return bytes(body)
    raise NoFullText


def locations(paper):
    """Defer additional DOI lookups until a user asks for the PDF."""
    yield from paper.pdfs
    if not paper.doi:
        return
    doi = quote(paper.doi, safe="/:")
    try:
        work = fetch(f"https://api.openalex.org/works/https://doi.org/{doi}",
                     {"select": "best_oa_location,locations"})
        for loc in [work.get("best_oa_location"), *(work.get("locations") or [])]:
            if isinstance(loc, dict) and loc.get("is_oa") and loc.get("pdf_url"):
                yield loc["pdf_url"]
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        pass
    try:
        work = fetch(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}", {"fields": "openAccessPdf"})
        yield (work.get("openAccessPdf") or {}).get("url")
    except (requests.RequestException, ValueError, AttributeError):
        pass


def import_paper(library, paper):
    name = filename(paper)
    if saved := library.inspect(name):
        return saved, False
    if paper.arxiv:
        try:
            return save_arxiv_paper(library, paper.arxiv, paper.title, paper.authors)
        except (requests.RequestException, ArxivNotFound):
            if not paper.pdfs:
                raise NoFullText from None

    tried = set()
    for url in locations(paper):
        if not isinstance(url, str) or url in tried:
            continue
        if len(tried) >= 3:
            break
        tried.add(url)
        try:
            data = download(url)
        except InvalidPDF:
            raise
        except (NoFullText, OSError, urllib3.exceptions.HTTPError, ValueError):
            continue
        return library.add(data, name, (paper.title[:240], paper.authors[:300], paper.arxiv))
    raise NoFullText
