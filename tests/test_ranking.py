from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import requests

from config import Settings
from discovery import Discovery, PROVIDERS, combine, crossref, group_titles, hit, openalex
from model_reports import model_query
from web import create_app


class RankingTests(unittest.TestCase):
    def test_exact_model_before_citations_and_unrelated_versions(self):
        official = hit("DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence",
                       arxiv="2606.19348", citations=2)
        older = hit("DeepSeek-V3 Technical Report", arxiv="2412.19437", citations=10000)
        newer = hit("DeepSeek-V4.1-Flash", arxiv="2609.19969", citations=1500)
        unrelated = hit("Author index", doi="10.1234/idx", citations=500)
        review = hit("DeepSeek V4 Technical Report", doi="10.1234/other", authors="A. Reviewer", citations=50)
        article = hit("Comparing DeepSeek-V4 and other models", doi="10.1234/review", citations=17)
        abstract = hit("Analysis of model training", doi="10.1234/train", citations=110,
                       abstract="We use DeepSeek-V4 for baseline comparisons.")
        for query in ("deepseek v4", "DeepSeek–V4", "DeepSeekV4", "DeepSeek 4", "техотчёт DeepSeek v4"):
            with self.subTest(query=query):
                rows = combine(query, {"A": [older, newer, unrelated, article, review, abstract],
                                       "B": [article, official]})
                self.assertEqual([p.citations for p in rows], [2, 50, 17, 110])
                self.assertTrue(rows[0].official_report)
                self.assertFalse(rows[1].official_report)

    def test_author_signal_without_manually_verified_id(self):
        team = hit("Nova-3: Reasoning models", authors="Nova Team, Jane Smith", doi="10.1234/a")
        analysis = hit("Measuring Nova-3", authors="Richard Jones", doi="10.1234/b", citations=90)
        rows = combine("Nova 3", {"A": [analysis, team]})
        self.assertEqual(rows[0].doi, team.doi)
        self.assertTrue(rows[0].original)
        self.assertFalse(rows[0].official_report)

    def test_broad_search_groups_and_orders_official_publications(self):
        journal = hit("DeepSeek-R1 incentivizes reasoning", doi="10.1038/s41586-025-09422-z", citations=100)
        v3 = hit("DeepSeek-V3 Technical Report", arxiv="2412.19437", citations=50)
        preprint = hit("DeepSeek-R1: Incentivizing Reasoning", arxiv="2501.12948", citations=40)
        other = hit("DeepSeek", doi="10.1234/unrelated", citations=300)
        rows = combine("deepseek", {"A": [other, v3, preprint], "B": [journal]})
        self.assertEqual([row.citations for row in rows], [100, 50, 300])
        self.assertEqual(rows[0].sources, ("A", "B"))

    def test_citations_beat_provider_position_for_similar_matches(self):
        items = [hit("Transformers and " + str(i), doi=f"10.1234/{i}", citations=n)
                 for i, n in enumerate((None, 0, 4, 25))]
        rows = combine("Transformers", {"A": items, "B": items[:3]})
        self.assertEqual([p.citations for p in rows], [25, 4, 0, None])

    def test_year_then_citations_and_relevance_ties(self):
        # Input order is the original relevance order.
        items = [hit(f"Orbit {i}", doi=f"10.1234/{i}", year=year, citations=citations)
                 for i, (year, citations) in enumerate((
                     (2025, 800), (2026, None), (2025, 8), (None, 1000),
                     (2026, 0), (2026, 3), (2026, 50), (2026, 3), (2024, 900),
                 ))]
        self.assertEqual([g[0] for g in group_titles(items)],
                         [items[i] for i in (6, 5, 7, 4, 1, 0, 2, 8, 3)])

    def test_newest_namesake_represents_its_group(self):
        older = hit("Orbit", doi="10.1234/a", year=2025, citations=400)
        newer = hit("Orbit", doi="10.1234/b", year=2026, citations=2)
        other = hit("Orbit experiments", doi="10.1234/c", year=2026, citations=3)
        self.assertEqual(group_titles([older, other, newer]), [[other], [newer, older]])

    def test_default_order_of_both_sections_survives_partial_updates(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        client = create_app(Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")).test_client()
        papers = [hit("Orbit " + title, doi=f"10.1234/{i}", year=year, citations=citations)
                  for i, (title, year, citations) in enumerate((
                      ("archival study", 2025, 300),
                      ("A Technical Report", 2025, 150),
                      ("B Technical Report", 2026, 0),
                      ("C Technical Report", 2026, 2),
                      ("first study", 2026, 1),
                      ("second study", 2026, 10),
                  ))]
        args = {"q": "Orbit", "source": "Crossref", "complete": "1"}
        with patch.dict(PROVIDERS, {"Crossref": lambda query: papers}):
            for headers in ({}, {"X-Article-Update": "1"}):
                page = client.get("/articles", query_string=args, headers=headers).get_data(as_text=True)
                self.assertIn('<option value="year">По году, затем по цитированиям</option>', page)
                self.assertLess(page.index('value="year"'), page.index('value="rank"'))
                positions = [page.index(papers[i].title) for i in (3, 2, 1, 5, 4, 0)]
                self.assertEqual(positions, sorted(positions))
                self.assertLess(positions[2], page.index("Статьи по теме"))
                self.assertLess(page.index("Статьи по теме"), positions[3])
                self.assertEqual(page.count('data-rank="'), len(papers))

    def test_canonical_title_search_does_not_change_topic_queries(self):
        with patch("discovery.fetch", return_value={"results": []}) as fetch:
            list(openalex("DeepSeek-V4"))
            params = fetch.call_args.args[1]
            self.assertIn("title.search:DeepSeek V4", params["filter"])
            self.assertEqual(params["sort"], "cited_by_count:desc")
            self.assertNotIn("dataset", params["filter"])
            list(openalex("DeepSeek in physics"))
            self.assertEqual(fetch.call_args.args[1]["search"], "DeepSeek in physics")
        for query in ["DeepSeek V40", "deepseek in medicine", "R1", "DeepSeek V4 versus V3"]:
            self.assertEqual(model_query(query), (query, ()))
        self.assertEqual(model_query("DeepSeek V4.1 Flash")[1], ("2609.19969",))

    def test_report_counts_survive_a_different_query_but_expire(self):
        discovery = Discovery()
        self.addCleanup(discovery.pool.shutdown)
        paper = hit("DeepSeek-V3 Technical Report", arxiv="2412.19437", citations=91)
        with patch.dict(PROVIDERS, {"OpenAlex": lambda query: [paper]}):
            discovery.search("DeepSeek-V3", "OpenAlex")
        rows, _, _ = discovery.page("DeepSeek", follow=1)
        self.assertEqual((rows[0].arxiv, rows[0].citations), (paper.arxiv, 91))
        arxiv_only, _, _ = discovery.page("DeepSeek V3", "arXiv", follow=1)
        self.assertIsNone(arxiv_only[0].citations)
        with patch("discovery.monotonic", return_value=float("inf")):
            expired, _, _ = discovery.page("DeepSeek V3", follow=1)
            self.assertIsNone(expired[0].citations)

    def test_outage_and_single_provider_filter(self):
        discovery = Discovery()
        self.addCleanup(discovery.pool.shutdown)
        with patch("discovery.fetch", side_effect=requests.Timeout()):
            rows, failed = discovery.search("DeepSeek V4")
            self.assertEqual(len(failed), len(PROVIDERS))
            self.assertEqual([p.arxiv for p in rows], ["2606.19348"])
            self.assertIsNone(rows[0].citations)
            self.assertEqual(discovery.search("DeepSeek V4", "Crossref")[0], [])

    def test_result_page_keeps_verified_report_and_pdf_actions_after_update(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        client = create_app(Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")).test_client()
        rows = [hit("An analysis of DeepSeek V4", doi="10.1234/xyz", citations=200),
                hit("DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence",
                    doi="10.48550/arXiv.2606.19348", citations=33)]
        with patch.dict(PROVIDERS, {**dict.fromkeys(PROVIDERS, lambda q: []), "OpenAlex": lambda q: rows}):
            args = {"q": "DeepSeek V4", "complete": "1"}
            page = client.get("/articles", query_string=args).get_data(as_text=True)
            update = client.get("/articles", query_string=args, headers={"X-Article-Update": "1"}).get_data(as_text=True)
            for html in (page, update):
                self.assertEqual(html.count("Официальный отчёт"), 1)
                self.assertLess(html.index("Цитирований: 33"), html.index("Цитирований: 200"))
                self.assertEqual(html.count('data-save="2606.19348"'), 1)
                self.assertIn('href="https://arxiv.org/pdf/2606.19348"', html)
                self.assertIn('data-action="chat"', html)
                self.assertIn("По цитируемости", html)

    def test_report_priority_for_unlisted_names_and_non_model_subjects(self):
        for topic in ("Polar Lab", "Omega V2", "graph learning", "городской транспорт"):
            with self.subTest(topic=topic):
                unrelated = hit("Technical report on ocean optics", doi="10.1234/1", citations=500)
                general = hit(topic, doi="10.1234/2", citations=200)
                secondary = hit("A review of " + topic + " Technical Report", doi="10.1234/3", citations=300)
                report = hit(topic + " Technical Report", doi="10.1234/4", citations=7)
                typed = hit("Results for " + topic, kind="report", doi="10.1234/5", citations=16)
                rows = combine(topic, {"A": [unrelated, general, secondary, report, typed]})
                self.assertEqual([r.doi for r in rows if r.report], [typed.doi, report.doi])
                self.assertTrue(all(r.report and not r.official_report for r in rows[:2]))
                self.assertFalse(any(r.report for r in rows[2:]))

    def test_report_evidence_and_deduplication_across_providers(self):
        plain = hit("Falcon 7 scaling experiments", doi="10.2345/1", citations=40)
        by_type = hit("Falcon 7 scaling experiments", doi="10.2345/1", kind="report", citations=2)
        by_note = hit("Falcon-7 performance", doi="10.2345/2", note="Tech. Report 2026-123")
        by_abstract = hit("Scaling advances", abstract="In this technical report we present Falcon 7.", doi="10.2345/3")
        review = hit("A survey of Falcon 7", abstract="We cite the Falcon 7 technical report.", doi="10.2345/4")
        other = hit("Falcon 7.1 Technical Report", doi="10.2345/5")
        rows = combine("Falcon 7", {"A": [plain, review, other], "B": [by_type, by_note, by_abstract]})
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(r.report for r in rows), 3)
        self.assertEqual(rows[0].citations, 40)
        self.assertEqual(rows[0].sources, ("A", "B"))

    def test_aliases_and_verified_organization_scope(self):
        for q in ["DeepSeek В4", "DeepSeek V4 техрепорт", "DeepSeek, V4", '"DeepSeek V4"', "Дипсик v4"]:
            self.assertEqual(model_query(q)[1], ("2606.19348",))
        self.assertEqual(model_query("технический отчёт про транспорт"), ("транспорт", ()))
        self.assertEqual(model_query("NVIDIA Nemotron 3 Super")[1], ("2604.12374",))
        self.assertEqual(model_query("Qwen2.5 Technical Report")[1], ("2412.15115",))
        d = Discovery()
        self.addCleanup(d.pool.shutdown)
        rows, _, _ = d.page("NVIDIA", follow=1)
        self.assertTrue(rows)
        self.assertTrue(all(r.authors == "NVIDIA" and r.official_report and r.report for r in rows))

    def test_company_byline_and_affiliation_without_name_in_title(self):
        byline = hit("Model A technical report", doi="10.1234/1", authors="Orbital Labs")
        organization = hit("Model B", doi="10.1234/2", kind="report", organization="Orbital Labs")
        rows = combine("Orbital Labs", {"A": [byline, organization]})
        self.assertTrue(all(row.report for row in rows))
        self.assertIsNone(hit("NVIDIA NCP Exam Dumps", kind="report", doi="10.1234/spam"))

    def test_related_items_use_report_terms_to_break_ties(self):
        report = hit("Orchid: Technical Report on Sparse Attention", doi="10.1000/a")
        plain = hit("Orchid benchmarking in the wild", doi="10.1000/b", citations=9)
        closely_related = hit("Faster sparse attention with Orchid", doi="10.1000/c", citations=9)
        rows = combine("Orchid", {"A": [plain, closely_related, report]})
        self.assertEqual([r.doi for r in rows], [report.doi, closely_related.doi, plain.doi])

    def test_supplement_finds_reports_outside_normal_top_results(self):
        def fake(url, params, **kwargs):
            if "openalex.org" not in url:
                raise requests.Timeout()
            if "technical report" in params["filter"]:
                return {"results": [{"id": "W5", "title": "PolarLab Technical Report", "type": "preprint"}]}
            return {"results": [{"id": "W6", "title": "Comparing PolarLab results", "cited_by_count": 123}]}

        d = Discovery()
        self.addCleanup(d.pool.shutdown)
        with patch("discovery.fetch", side_effect=fake), patch("discovery.sleep"):
            rows, _ = d.search("PolarLab")
            self.assertEqual([r.report for r in rows], [True, False])
            self.assertEqual(rows[0].sources, ("OpenAlex",))
            self.assertEqual(d.suggestions("PolarLab")[0].url, rows[0].url)

    def test_local_hints_and_rendered_groups(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        client = create_app(Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")).test_client()
        with patch("discovery.fetch") as fetch:
            hint = client.get("/api/articles/suggestions", query_string={"q": "DeepSeek В4"}).json
            self.assertEqual(len(hint), 1)
            self.assertEqual(hint[0]["url"], "/articles?q=DeepSeek+V4")
            self.assertEqual(client.get("/api/articles/suggestions?q=unlisted").json, [])
            fetch.assert_not_called()
        def fake(q):
            return [hit("Анализ телескопа", doi="10.8888/analysis", citations=900),
                    hit("Телескоп. Технический отчёт", doi="10.8888/report", citations=1)]
        with patch.dict(PROVIDERS, {"Crossref": fake}):
            args = {"source": "Crossref", "q": "телескоп", "complete": "1"}
            page = client.get("/articles", query_string=args).get_data(as_text=True)
            self.assertLess(page.index("Технические отчёты"), page.index("Телескоп. Технический отчёт"))
            self.assertLess(page.index("Телескоп. Технический отчёт"), page.index("Статьи по теме"))
            self.assertLess(page.index("Статьи по теме"), page.index("Анализ телескопа"))
            self.assertNotIn("Официальный отчёт", page)
            self.assertEqual(page.count('data-action="chat"'), 2)

    def test_numbered_subject_does_not_promote_formula_or_suffixed_name(self):
        report = hit("Phi-3 Technical Report", doi="10.5555/a", citations=1)
        formula = hit("Angles Alpha (Phi(2)) And Gamma (Phi(3))", kind="report", doi="10.5555/b", citations=80)
        analysis = hit("Safety evaluation of Phi‑3", doi="10.5555/c", citations=5)
        phage = hit("Bacteriophage Phi-3-T", doi="10.5555/d", citations=200)
        rows = combine("Phi-3", {"A": [formula, phage, report, analysis]})
        self.assertEqual([r.doi for r in rows[:2]], [report.doi, analysis.doi])
        self.assertEqual(sum(r.report for r in rows), 1)
        self.assertTrue(combine("Phi(3)", {"A": [formula]})[0].report)

    def test_crossref_uncited_deposits_and_exam_ads(self):
        titles = ["Updated NCP-AIN Exam Questions for NVIDIA Certification",
                  "Pass NVIDIA Exam with Real Practice Questions", "Prepare Exam with Latest NVIDIA Dumps",
                  "NVIDIA Practice Test Questions with PDF", "NVIDIA-Certified Professional Exam Guide",
                  "Updated NVIDIA Practice Tests & Questions", "NVIDIA commentary",
                  "NVIDIA Technical Report", "NVIDIA systems"]
        items = [{"title": [title], "type": "report", "DOI": f"10.1234/{i}",
                  "publisher": "NVIDIA" if title == "NVIDIA systems" else "Generic Repository",
                  "is-referenced-by-count": 0} for i, title in enumerate(titles)]
        with patch("discovery.fetch", return_value={"message": {"items": items}}):
            papers = [p for p in crossref("NVIDIA") if p]
        self.assertEqual([p.title for p in papers], titles[-3:])
        rows = combine("NVIDIA", {"Crossref": papers})
        self.assertEqual([p.report for p in rows], [True, True, False])
        self.assertIsNotNone(hit("How students pass clinical exams", doi="10.5555/a"))

    def test_primary_glm_papers_and_specific_intent(self):
        d = Discovery()
        self.addCleanup(d.pool.shutdown)
        with patch("discovery.fetch") as fetch:
            for q in ["glm", "ГЛМ", "GLM LLM", "GLM technical report"]:
                rows, _, _ = d.page(q, follow=True)
                self.assertEqual({row.arxiv for row in rows if row.original},
                                 {"2602.15763", "2508.06471", "2406.12793", "2210.02414", "2103.10360"})
                self.assertEqual(d.suggestions(q)[0].arxiv, "2602.15763")
            for q, identifier in (("GLM-4.5", "2508.06471"), ("ГЛМ 5", "2602.15763"),
                                  ("ChatGLM", "2406.12793"), ("GLM-TTS", "2512.14291"),
                                  ("GLM OCR", "2603.10910"), ("Гигачат", "2506.09440"),
                                  ("GigaChat Audio", "2607.10387")):
                self.assertEqual([p.arxiv for p in d.suggestions(q)], [identifier])
            fetch.assert_not_called()
        for q in ["GLM regression", "GLM-5.1", "GLM statistics", "GLM in medicine"]:
            self.assertEqual(model_query(q), (q, ()))
        self.assertEqual(d.page("GLM", "Crossref", follow=True)[0], [])

    def test_glm_disambiguation_and_acl_deduplication(self):
        papers = [hit("Generalized linear models (GLM)", doi="10.1234/1"),
                  hit("Geostationary Lightning Mapper GLM-17", doi="10.1234/2"),
                  hit("GLM-5 research", arxiv="2602.15763"),
                  hit("GLM-TTS Technical Report", arxiv="2512.14291"),
                  hit("Evaluating ChatGLM on reasoning tasks", doi="10.1234/3")]
        found = combine("GLM", {"arXiv": papers})
        self.assertEqual([p.title for p in found], [p.title for p in papers[2:]])
        self.assertEqual([p.original for p in found], [True, False, False])
        self.assertTrue(combine("GLM regression", {"A": papers[:1]}))
        arxiv = hit("GigaChat Family", authors="GigaChat Team", arxiv="2506.09440", citations=8)
        acl = hit("GigaChat Family", authors="Valentin Mamedov", doi="10.18653/v1/2025.acl-demo.10", citations=21)
        merged, = combine("GigaChat", {"arXiv": [arxiv], "OpenAlex": [acl]})
        self.assertTrue(merged.original)
        self.assertEqual((merged.citations, merged.sources), (21, ("arXiv", "OpenAlex")))

    def test_openalex_finds_missing_originals_by_doi(self):
        def answer(url, params):
            if params["filter"].startswith("doi:"):
                self.assertIn("10.48550/arXiv.2508.06471", params["filter"])
                return {"results": [{"doi": "10.48550/arXiv.2508.06471", "title": "GLM-4.5",
                                     "type": "preprint", "cited_by_count": 16}]}
            return {"results": [{"doi": "10.48550/arXiv.2512.14291", "title": "GLM-TTS Technical Report",
                                 "cited_by_count": 45}]}
        d = Discovery()
        self.addCleanup(d.pool.shutdown)
        with patch("discovery.fetch", side_effect=answer) as fetch, patch("discovery.sleep"):
            rows, failed = d.search("GLM", "OpenAlex")
            self.assertFalse(failed)
            self.assertEqual([p.arxiv for p in rows], ["2508.06471", "2512.14291"])
            self.assertEqual(rows[0].sources, ("OpenAlex",))
            self.assertTrue(rows[0].original)
            self.assertFalse(rows[1].original)
            self.assertEqual(d.search("ГЛМ", "OpenAlex")[0], rows)
            self.assertEqual(fetch.call_count, 2)

    def test_originals_stay_first_after_year_sort_and_catalog_updates(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        settings = Settings(root / "pdfs", root / "papers.txt", root / "events.db", "", "", "")
        cases = [
            ("Гигачат", "2506.09440", "GigaChat Audio", "2607.10387", "GigaChat"),
            ("GLM", "2602.15763", "GLM-OCR Technical Report", "2603.10910", "GLM-5"),
            ("DeepSeek V4", "2606.19348", "DeepSeek V4 Technical Report", "2601.01234", "DeepSeek V4"),
        ]
        for q, identifier, other_title, other_id, subject in cases:
            client = create_app(settings).test_client()
            extra = hit(other_title, arxiv=other_id, year=2027, citations=10000)
            study = hit("Evaluating " + subject, doi="10.1234/study", year=2028, citations=20000)
            with self.subTest(q=q), patch.dict(PROVIDERS, dict.fromkeys(PROVIDERS, lambda query: [extra, study])):
                for headers in ({}, {"X-Article-Update": "1"}):
                    page = client.get("/articles", query_string={"q": q, "complete": 1},
                                      headers=headers).get_data(as_text=True)
                    self.assertIn("Оригинальные работы", page)
                    first = page.split('<article class="card">')[1]
                    self.assertIn("arxiv.org/abs/" + identifier, first)
                    self.assertIn('data-action="chat"', first)
                    self.assertIn("arxiv.org/pdf/" + identifier, first)
                    self.assertIn(other_title, page)
                    self.assertIn(study.title, page)
