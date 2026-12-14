from pathlib import Path
from tempfile import TemporaryDirectory
import re
from threading import Event
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import requests

from config import Settings
from discovery import Discovery, PROVIDERS, arxiv, combine, crossref, hit, openalex, pubmed, scholar
from library import InvalidPDF
from paper_access import NoFullText, download
from test_web import article
from web import create_app


class SearchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")
        self.client = create_app(self.settings).test_client()

    def test_explicit_external_query_only_and_translation(self):
        with patch("discovery.fetch") as fetch:
            home = self.client.get("/").get_data(as_text=True)
            index = home.split('<nav class="index-panel"', 1)[1].split('</nav>', 1)[0]
            self.assertIn('href="/articles" data-discover>Все статьи</a>', index)
            self.assertEqual(home.count('href="/articles"'), 2)
            self.assertNotIn("data-upload", index)
            self.assertEqual(home.count("data-upload"), 1)
            library = home.split('<section id="library"', 1)[1].split('</section>', 1)[0]
            self.assertIn("data-upload", library)
            self.client.get("/api/papers?q=sample")
            self.assertIn("Все статьи".encode(), self.client.get("/articles").data)
            self.assertIn(b"All papers", self.client.get("/language/en?next=/articles", follow_redirects=True).data)
            for args in [{"q": " "}, {"q": "!"}, {"q": "a"*161}, {"source": "other", "q": "test"}]:
                self.assertEqual(self.client.get("/articles", query_string=args).status_code, 400)
            fetch.assert_not_called()

    def test_import_button_and_saved_paper(self):
        paper = hit("Transformer", arxiv="1706.03762v7")
        with patch.dict(PROVIDERS, {"arXiv": lambda query: [paper]}):
            args = {"q": "transformer", "source": "arXiv"}
            result = self.client.get("/articles", query_string=args)
            self.assertIn(b'data-save="1706.03762"', result.data)
            (self.settings.pdf_dir / "demo.pdf").write_bytes(article("Transformer", "Hello"))
            (self.settings.pdf_dir / "demo.meta.json").write_text('["Transformer", "Author", "1706.03762"]')
            result = self.client.get("/articles", query_string=args)
            self.assertIn(b"/assistant/demo.pdf", result.data)
            self.assertNotIn(b'data-save=', result.data)

    def test_partial_results_cache_and_escaping(self):
        def error(q):
            raise requests.Timeout()
        with patch.dict(PROVIDERS, {**dict.fromkeys(PROVIDERS, error), "Crossref": crossref}), \
                patch("discovery.fetch", return_value={"message": {"items": [
                    {"title": ["<b>New</b> paper"], "DOI": "10.1234/abc", "issued": {"date-parts": [[2024]]}},
                ]}}) as get:
            result = self.client.get("/articles", query_string={"q": 'Title"><script>alert(1)</script>'})
            self.assertEqual(result.status_code, 200)
            self.assertIn(b"https://doi.org/10.1234/abc", result.data)
            self.assertIn(b"New paper", result.data)
            self.assertNotIn(b"<script>alert", result.data)
            self.assertIn("Часть каталогов".encode(), result.data)
            self.assertIn(b"https://arxiv.org/search/", result.data)
            self.client.get("/articles", query_string={"q": 'Title"><script>alert(1)</script>'})
            get.assert_called_once()

    def test_distinguishes_no_results_from_failures_and_throttles(self):
        with patch("discovery.fetch", return_value={"results": []}) as get:
            result = self.client.get("/articles?q=absent&source=OpenAlex")
            self.assertIn("Совпадений нет".encode(), result.data)
            result = self.client.get("/articles?q=again&source=OpenAlex")
            self.assertIn("временно недоступны".encode(), result.data)
            get.assert_called_once()

    def test_arxiv_parsing_and_version(self):
        xml = ElementTree.fromstring("""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <id>http://arxiv.org/abs/1706.03762v3</id><title>Attention</title>
          <published>2017-06-01</published><author><name>Test Author</name></author>
          <summary>Example</summary></entry></feed>""")
        with patch("discovery.fetch", return_value=xml) as get:
            row, = arxiv("https://arxiv.org/abs/1706.03762")
            self.assertEqual(get.call_args.args[1]["id_list"], "1706.03762")
            self.assertEqual((row.year, row.authors, row.arxiv), (2017, "Test Author", "1706.03762"))

    def test_openalex_arxiv_doi_is_importable_and_merges_with_preprint(self):
        title = "Attention Is All You Need"
        doi = "https://doi.org/10.48550/arXiv.1706.03762"
        with patch("discovery.fetch", return_value={"results": [{"title": title, "doi": doi}]}):
            paper, = openalex(title)
            self.assertEqual(paper.url, "https://arxiv.org/abs/1706.03762")
            page = self.client.get("/articles", query_string={"q": title, "source": "OpenAlex"})
            self.assertIn(b'data-save="1706.03762"', page.data)
        other = hit("A variant title", arxiv="1706.03762v7")
        merged, = combine(title, {"arXiv": [other], "OpenAlex": [paper]})
        self.assertEqual(merged.sources, ("arXiv", "OpenAlex"))
        self.assertFalse(hit(title, doi="10.1234/arxiv.1706.03762").arxiv)

    def test_exact_identifier_when_arxiv_offline(self):
        wrong = hit("98/03762", doi="10.1234/03762")
        self.assertEqual(combine("1706.03762", {"Crossref": [wrong]}), [])
        with patch("discovery.fetch", side_effect=requests.Timeout()) as fetch:
            page = self.client.get("/articles?q=1706.03762")
            fetch.assert_called_once()
            self.assertIn(b"https://arxiv.org/abs/1706.03762", page.data)
            self.assertNotIn("Совпадений нет".encode(), page.data)
            (self.settings.pdf_dir / "demo.pdf").write_bytes(article("Transformer", "Hello"))
            (self.settings.pdf_dir / "demo.meta.json").write_text('["Transformer", "Author", "1706.03762"]')
            self.assertIn(b"/assistant/demo.pdf", self.client.get("/articles?q=1706.03762").data)

    def test_provider_ids_and_rank_fusion(self):
        examples = [
            {"results": [{"id": "https://openalex.org/W123", "title": "A study", "doi": "https://doi.org/10.1234/a"}]},
            {"data": [{"title": "Study", "externalIds": {"ArXiv": "2101.12345", "DOI": "10.1234/A"},
                       "authors": [{"name": "Jane"}], "abstract": "Sample text"}]},
            {"resultList": {"result": [{"id": "11", "source": "MED", "title": "Other title", "doi": "10.1234/a"}]}},
        ]
        other = hit("Unrelated", doi="10.1234/zzz")
        with patch("discovery.fetch", side_effect=examples):
            results = combine("keyword", {"OpenAlex": [other, *openalex("q")],
                                          "Semantic Scholar": list(scholar("q")), "PubMed": list(pubmed("q"))})
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].sources, ("OpenAlex", "Semantic Scholar", "PubMed"))
        self.assertEqual((results[0].arxiv, results[0].authors), ("2101.12345", "Jane"))
        self.assertIsNone(hit("bad", doi="javascript:alert(1)", arxiv="https://invalid.test/x"))

    def test_same_title_different_dois_and_exact_query(self):
        title = "Attention Is All You Need"
        a = hit(title, doi="10.1234/1", year=2017, citations=120)
        b = hit(title, doi="10.1234/2", year=2017, citations=2)
        results = combine(title, {"OpenAlex": [a], "Crossref": [b]})
        self.assertEqual([x.doi for x in results], ["10.1234/1", "10.1234/2"])

    def test_limit_response_and_retry_after(self):
        search = Discovery()
        self.addCleanup(search.pool.shutdown)
        limited = requests.Response()
        limited.status_code = 429
        limited.headers["Retry-After"] = "120"
        with patch("discovery.fetch", side_effect=requests.HTTPError(response=limited)) as get, \
                patch("discovery.monotonic", side_effect=[1, 1, 1, 2, 15, 15]):
            self.assertEqual(search.search("paper", "Crossref"), ([], ["Crossref"]))
            self.assertEqual(search.search("more", "Crossref"), ([], ["Crossref"]))
            get.assert_called_once()

    def test_duplicates_keep_best_citation_count_and_other_titles(self):
        title = "Testing a shared title!"
        first = hit(title, doi="10.1234/1", authors="A. García", year=2023, citations=17)
        second = hit("Testing a shared title", arxiv="2312.00001", authors="Garcia A", year=2024, citations=29)
        third = hit(title, doi="10.1234/3", authors="John Smith", year=2023, citations=3)
        rows = combine(title, {"OpenAlex": [first, second, third], "Semantic Scholar": [first]})
        self.assertEqual(len(rows), 2)
        self.assertEqual((rows[0].citations, rows[0].arxiv, rows[0].doi), (29, "2312.00001", "10.1234/1"))
        with patch.dict(PROVIDERS, {"OpenAlex": lambda q: [first, second, third]}):
            page = self.client.get("/articles?q=Testing&source=OpenAlex").get_data(as_text=True)
            self.assertEqual(page.count('class="result-group"'), 1)
            self.assertIn("Другие работы с таким названием (1)", page)
            self.assertIn("Цитирований: 29", page)
            self.assertNotIn("Цитирований: 17", page)
            self.assertEqual(page.count('data-action="chat"'), 2)

    def test_bridge_merges_earlier_separate_records(self):
        a = hit("Journal", doi="10.1234/work", citations=17)
        b = hit("Preprint", arxiv="2101.12345", citations=29)
        c = hit("Both", arxiv="2101.12345", doi="10.1234/work", pdfs=["https://example.org/a.pdf"])
        merged, = combine("test", {"Crossref": [a], "arXiv": [b], "Semantic Scholar": [c]})
        self.assertEqual(merged.citations, 29)
        self.assertEqual(merged.pdfs, c.pdfs)
        self.assertEqual(len(merged.sources), 3)

    def test_progressive_search_does_not_wait_or_rerun_slow_sources(self):
        gate = Event()
        slow = Mock(side_effect=lambda q: [hit("Slow result", doi="10.1234/slow")] if gate.wait(4) else [])
        providers = dict.fromkeys(PROVIDERS, lambda q: [])
        providers.update({"Crossref": slow, "OpenAlex": lambda q: [hit("Quick result", doi="10.1234/fast")]})
        with patch.dict(PROVIDERS, providers):
            try:
                first = self.client.get("/articles?q=Results").get_data(as_text=True)
                self.assertIn('data-remaining="1"', first)
                self.assertIn("Quick result", first)
                self.assertNotIn("Slow result", first)
            finally:
                gate.set()
            final = self.client.get("/articles?q=Results", headers={"X-Article-Update": "1"}).get_data(as_text=True)
            self.assertNotIn("data-remaining", final)
            self.assertIn("Quick result", final)
            self.assertIn("Slow result", final)
            self.assertNotIn("<html", final)
            slow.assert_called_once()

    def ticket(self, paper):
        with patch.dict(PROVIDERS, {"Crossref": lambda q: [paper]}):
            page = self.client.get("/articles?q=search&source=Crossref").get_data(as_text=True)
            return re.search(r'data-ticket="([^"]+)"', page)[1]

    def test_doi_to_full_text_then_chat_and_reuse(self):
        pdf = article("Paper", "Transformers use attention for sequence modelling.")
        paper = hit("Search test paper", doi="10.1234/abc", authors="Joe Smith")
        request = {"ticket": self.ticket(paper)}
        loc = {"is_oa": True, "pdf_url": "https://example.org/a.pdf"}
        with patch("paper_access.fetch", return_value={"best_oa_location": loc}) as lookup, \
                patch("paper_access.download", return_value=pdf) as download:
            response = self.client.post("/api/articles/import", json=request)
            self.assertEqual(response.status_code, 201)
            name = response.json["paper"]["file"]
            self.assertEqual(self.client.post("/api/articles/import", json=request).status_code, 200)
            download.assert_called_once_with(loc["pdf_url"])
            lookup.assert_called_once()
            self.assertIn(b"Search test paper", self.client.get("/assistant/" + name).data)
            saved = self.client.get("/articles?q=search&source=Crossref").data
            self.assertIn(("/assistant/" + name).encode(), saved)
            result = self.client.post("/api/ask", json={"file": name, "question": "How does attention work?"})
            self.assertEqual(result.json["sources"][0]["file"], name)

    def test_no_access_and_invalid_tickets_never_create_papers(self):
        ticket = self.ticket(hit("Closed article", doi="10.1234/xyz"))
        with patch("paper_access.fetch", return_value={}) as fetch:
            for body in [{"url": "https://invalid.test"}, {"ticket": "fake" + ticket}]:
                self.assertEqual(self.client.post("/api/articles/import", json=body).status_code, 400)
            fetch.assert_not_called()
            self.assertEqual(self.client.post("/api/articles/import", json={"ticket": ticket}).status_code, 404)
        self.assertEqual(self.client.get("/api/papers").json, [])

    def test_arxiv_import_from_chat_button(self):
        ticket = self.ticket(hit("A paper", arxiv="2101.12345"))
        with patch("arxiv_import.requests.get") as get:
            reply = get.return_value.__enter__.return_value
            reply.status_code = 200
            reply.iter_content.return_value = [article("Preprint", "Full paper body")]
            saved = self.client.post("/api/articles/import", json={"ticket": ticket})
            self.assertEqual(saved.json["paper"]["file"], "arxiv-2101_12345.pdf")
            self.assertEqual(saved.json["paper"]["title"], "A paper")

    def test_sources_extract_public_pdf_locations(self):
        url = "https://example.org/oa.pdf"
        with patch("discovery.fetch", side_effect=[
            {"results": [{"id": "W11", "title": "a", "best_oa_location": {"pdf_url": url}}]},
            {"data": [{"title": "b", "paperId": "f"*40, "openAccessPdf": {"url": url}}]},
            {"resultList": {"result": [{"id": "11", "title": "c", "source": "MED", "hasPDF": "Y",
                                         "isOpenAccess": "Y", "pmcid": "PMC1234"}]}},
        ]):
            self.assertEqual(next(openalex("q")).pdfs, (url,))
            self.assertEqual(next(scholar("q")).pdfs, (url,))
            self.assertEqual(next(pubmed("q")).pdfs, ("https://europepmc.org/articles/PMC1234?pdf=render",))

    def test_full_text_redirect_and_size_validation(self):
        with patch("paper_access.socket.getaddrinfo") as resolve, \
                patch("paper_access.urllib3.HTTPSConnectionPool") as pool:
            resolve.return_value = [(None, None, None, None, ("127.0.0.1", 443))]
            with self.assertRaises(ValueError):
                download("https://example.org/a.pdf")
            pool.assert_not_called()
            resolve.side_effect = [[(None, None, None, None, ("8.8.8.8", 443))], resolve.return_value]
            reply = pool.return_value.__enter__.return_value.urlopen.return_value.__enter__.return_value
            reply.status = 302
            reply.headers = {"Location": "https://example.org/new"}
            with self.assertRaises(ValueError):
                download("https://example.org/a.pdf")
            self.assertEqual(pool.call_count, 1)
            resolve.side_effect = None
            resolve.return_value = [(None, None, None, None, ("8.8.8.8", 443))]
            reply.status = 200
            reply.headers = {"Content-Length": "99999999"}
            with self.assertRaises(InvalidPDF):
                download("https://example.org/a.pdf")
            reply.headers = {}
            reply.stream.return_value = [b"<html>not a PDF"]
            with self.assertRaises(NoFullText):
                download("https://example.org/a.pdf")

    def test_edited_query_gets_next_slot(self):
        gate, entered = Event(), Event()
        calls = []

        def provider(query):
            calls.append(query)
            if query == "first":
                entered.set()
                gate.wait(4)
            return [hit(query, doi="10.1234/" + query)]

        d = Discovery()
        self.addCleanup(d.pool.shutdown)
        with patch.dict(PROVIDERS, {"Crossref": provider}):
            try:
                self.assertEqual(d.page("first", "Crossref")[2], 1)
                self.assertTrue(entered.is_set())
                self.assertEqual(d.page("second", "Crossref")[2], 1)
                self.assertEqual(calls, ["first"])
            finally:
                gate.set()
            rows, failed, remaining = d.page("second", "Crossref", follow=1)
            self.assertEqual([row.title for row in rows], ["second"])
            self.assertEqual((failed, remaining), ([], 0))
            self.assertEqual(calls, ["first", "second"])
