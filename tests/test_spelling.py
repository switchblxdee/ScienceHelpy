from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import requests

from config import Settings
from discovery import Discovery, PROVIDERS, hit
from search_spelling import spelling
from web import create_app


class SpellingTests(unittest.TestCase):
    def test_scientific_names_and_versions(self):
        for typed, expected in (
            ("Nemoron", "Nemotron"), ("nemotorn", "Nemotron"), ("Nemotronn", "Nemotron"),
            ("nematron", "Nemotron"), ("нематрон", "Nemotron"),
            ("NVIDAI Nemoron 3 Nano", "NVIDIA Nemotron 3 Nano"),
            ("DeepSek V4.1", "DeepSeek V4.1"), ("DeepSeak-R1", "DeepSeek-R1"),
            ("AlhpaFold2", "AlphaFold2"),
        ):
            with self.subTest(typed=typed):
                self.assertEqual(spelling(typed).text, expected)

    def test_context_and_general_dictionary(self):
        for typed, expected in (
            ("machnie learing", "machine learning"),
            ("reinforcment lerning", "reinforcement learning"),
            ("grahp nerual netwroks", "graph neural networks"),
            ("transfomers", "transformers"), ("satelilte", "satellite"),
            ("space exploraiton", "space exploration"), ("dinosuars", "dinosaurs"),
            ("машиное обчение", "машинное обучение"), ("биолгия", "биология"),
        ):
            with self.subTest(typed=typed):
                self.assertEqual(spelling(typed).text, expected)

    def test_preserve_identifiers_valid_terms_and_inflections(self):
        for query in ("10.1234/tre.nemoron", "https://doi.org/10.1234/Nemoron",
                      "arXiv:1706.03762v7", "1706.03762", "hep-th/9711200", '"Nemoron"',
                      "Nemoron OR NVIDIA", "GPT-4o", "BERT", "RAG", "DNA", "Qwen2.5",
                      "Nemotron 4.1", "DeepSeek V40", "Vaswani", "Jupyter", "neutron",
                      "квантовой механики", "вирусы", "машинного обучения"):
            with self.subTest(query=query):
                self.assertEqual(spelling(query).text, query)
        self.assertEqual(spelling("Nemoron", exact=True).text, "Nemoron")
        self.assertLessEqual(len(spelling("Nemoron " * 20).text), 160)

    def test_uncertain_edits_need_a_click(self):
        check = spelling("transfromre")
        self.assertEqual((check.text, check.suggestion), ("transfromre", "transformer"))

    def test_corrected_query_reuses_provider_result_and_rejects_irrelevant_hits(self):
        search = Discovery()
        self.addCleanup(search.pool.shutdown)
        old = hit("History of satellite design", doi="10.5555/history", year=1999)
        unrelated = hit("Freshwater crabs", doi="10.5555/crab", citations=500, year=1999)
        service = Mock(return_value=[unrelated, old])
        with patch.dict(PROVIDERS, {"Crossref": service}):
            results, failed = search.search("satelilte", "Crossref")
            self.assertFalse(failed)
            self.assertEqual([p.doi for p in results], [old.doi])
            search.search("satellite", "Crossref")
            service.assert_called_once_with("satellite")

    def test_corrected_reports_available_offline_and_in_suggestions(self):
        search = Discovery()
        self.addCleanup(search.pool.shutdown)
        with patch("discovery.fetch", side_effect=requests.Timeout()) as fetch:
            self.assertTrue(search.suggestions("Nemoron")[0].official_report)
            self.assertEqual(search.suggestions("DeepSek V4")[0].arxiv, "2606.19348")
            fetch.assert_not_called()
            for query in ("Nemoron", "нематрон", "NVIDIA Nemoron"):
                rows, _, _ = search.page(query, follow=True)
                self.assertEqual(len(rows), 3)
                self.assertTrue(all(r.report and r.official_report and "Nemotron" in r.title for r in rows))


class SpellingPageTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.client = create_app(Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")).test_client()

    def test_correction_original_toggle_and_updates(self):
        service = Mock(return_value=[hit("Nemotron tests", doi="10.1234/test")])
        args = dict(q="Nemoron", source="Crossref", complete=1)
        with patch.dict(PROVIDERS, {"Crossref": service}):
            page = self.client.get("/articles", query_string=args).get_data(as_text=True)
            self.assertIn('value="Nemoron"', page)
            self.assertIn("«Nemotron»", page)
            self.assertIn("Искать без исправлений", page)
            self.assertIn("/articles?q=Nemoron&amp;source=Crossref&amp;exact=1", page)
            update = self.client.get("/articles", query_string=args, headers={"X-Article-Update": "1"})
            self.assertIn("Nemotron tests", update.get_data(as_text=True))
            service.assert_called_once_with("Nemotron")
            with patch("discovery.monotonic", return_value=1e12):
                exact = self.client.get("/articles", query_string={**args, "exact": 1}).get_data(as_text=True)
            service.assert_called_with("Nemoron")
            self.assertNotIn("Искать без исправлений", exact)
            self.assertIn("/articles?q=Nemoron&amp;exact=1", exact)

    def test_suggestion_preserves_source_and_does_not_redirect(self):
        service = Mock(return_value=[])
        with patch.dict(PROVIDERS, {"arXiv": service}):
            page = self.client.get("/articles?q=transfromre&source=arXiv&complete=1").get_data(as_text=True)
        self.assertIn("Возможно, вы искали", page)
        self.assertIn("/articles?q=transformer&amp;source=arXiv", page)
        service.assert_called_once_with("transfromre")

    def test_english_correction_and_escaped_terms(self):
        self.client.get("/language/en")
        with patch.dict(PROVIDERS, {"arXiv": lambda query: []}):
            args = {"q": "Nemoron <script>", "source": "arXiv"}
            page = self.client.get("/articles", query_string=args).get_data(as_text=True)
        self.assertIn("Showing results for", page)
        self.assertIn("Search instead for", page)
        self.assertIn("Nemotron &lt;script&gt;", page)
        self.assertNotIn("<script>", page)
