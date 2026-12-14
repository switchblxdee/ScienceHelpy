from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf

from config import Settings
from library import IndexedPaper, Library, Page, Paper, read_pdf
from model_api import DIMENSIONS, EMBED_MODEL, RERANK_MODEL, OpenRouterRAG, ProviderError
from research import Research, search_queries
from retrieval import (CHUNK_SIZE, UNIT_SIZE, Passage, bm25, rrf, search, semantic_groups,
                       split_page, terms)
from web import create_app


def document(*pages):
    return IndexedPaper(Paper("a.pdf", "Test paper", "A", len(pages)),
                        tuple(Page(i, t) for i, t in enumerate(pages, 1)), "v1")


def passages(*texts):
    return [Passage("a.pdf", "Test", 1, t) for t in texts]


def vector(x, y):
    return [x, y] + [0] * (DIMENSIONS - 2)


class RankingTests(unittest.TestCase):
    def test_bm25_length_term_frequency_and_rare_terms(self):
        chunks = passages("Attention " + "irrelevant " * 90, "Attention layers", "Attention attention",
                          "Rarest example")
        ranked, rare, empty = bm25(chunks, ("attention", "attention rarest", "missing"))
        self.assertEqual(ranked, [2, 1, 0])
        self.assertEqual(rare[0], 3)
        self.assertEqual(empty, [])
        self.assertEqual(terms("Как работает GLM-4.5 и GPT-4?"), ["работает", "glm", "4", "5", "gpt", "4"])

    def test_rrf_combines_all_queries_not_just_the_first_match(self):
        self.assertEqual(rrf([[4, 1], [3, 1], [2, 1]]), [1, 4, 3, 2])
        self.assertEqual(rrf([[0, 1, 2], [2, 1]]), [2, 1, 0])
        pages = document("Neurons in the cortex", "Synapses", "Neurons in the cortex")
        hits = search([pages], ("neurons", "synapses"), 5)
        self.assertEqual({s["page"] for s in hits}, {1, 2})
        self.assertEqual(len(hits), 2)

    def test_semantic_boundaries_respect_topic_page_and_heading(self):
        items = passages("Heat", "Thermal", "Astronomy", "Next page", "New section")
        items[3] = replace(items[3], page=2)
        items[4] = replace(items[4], page=2, heading=True)
        vectors = {i: [1, 0] if i < 2 else [0, 1] for i in range(len(items))}
        self.assertEqual(semantic_groups(items, vectors), [[0, 1], [2], [3], [4]])
        self.assertEqual(semantic_groups(items, {}), [[0, 1, 2], [3], [4]])

    def test_long_sentences_headings_and_tables_preserve_all_text(self):
        text = "2.3 Methods\n\n" + "A sentence about optimization. " * 70 + "\n\n" + "x" * 2048
        parts = list(split_page(text))
        self.assertTrue(parts[0][1])
        self.assertTrue(parts[0][0].startswith("2.3 Methods A sentence"))
        self.assertTrue(parts[0][0].endswith("."))
        self.assertEqual("".join("".join(p.split()) for p, _ in parts), "".join(text.split()))
        self.assertTrue(all(0 < len(p) <= UNIT_SIZE for p, _ in parts))
        chunks = passages(*(p for p, _ in parts))
        for group in semantic_groups(chunks, {}):
            self.assertLessEqual(len(" ".join(chunks[i].text for i in group)), CHUNK_SIZE)

    def test_column_order_dehyphenation_and_physical_page_numbers(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            page = pdf.new_page()
            page.insert_text((55, 55), "left-to-\nright ob-\njective")
            page.insert_text((350, 55), "second column\nright side")
            entry = read_pdf(pdf.tobytes(), "paper.pdf")
        found = search([entry], ("objective",), 5)
        self.assertEqual(found[0]["page"], 2)
        self.assertIn("left-to-right objective second column", found[0]["text"])


class RetrievalAPITests(unittest.TestCase):
    def setUp(self):
        self.remote = OpenRouterRAG("test")
        self.addCleanup(self.remote._workers.shutdown)
        self.calls = []

    def provider(self, url, key, payload, timeout):
        self.calls.append(payload)
        self.assertEqual(key, "test")
        self.assertTrue(payload["model"].endswith(":free"))
        if url.endswith("/embeddings"):
            self.assertEqual(payload["model"], EMBED_MODEL)
            self.assertEqual(payload["dimensions"], DIMENSIONS)
            self.assertIn(payload["input_type"], ("query", "passage"))
            return {"data": [
                {"index": i, "embedding": vector(3, 0) if "cat" in text or "питомец" in text
                 else vector(0, 5)}
                for i, text in reversed(list(enumerate(payload["input"])))
            ]}
        self.assertEqual(url, "https://openrouter.ai/api/v1/rerank")
        self.assertEqual(payload["model"], RERANK_MODEL)
        self.assertEqual(payload["top_n"], len(payload["documents"]))
        return {"results": [{"index": i, "relevance_score": float("dog" in text)}
                            for i, text in enumerate(payload["documents"])]}

    def test_cross_language_dense_only_match_out_of_order_response_and_cache(self):
        with patch("model_api.post_json", side_effect=self.provider):
            for _ in range(2):
                result = search([document("a dog", "a cat")], ("питомец",), 5, self.remote)
                self.assertEqual([s["page"] for s in result], [2])
            search([document("a rabbit", "a cat")], ("питомец",), 5, self.remote)
        batches = [p["input"] for p in self.calls if p.get("input_type") == "passage"]
        self.assertEqual(batches, [["a dog", "a cat"], ["a rabbit"]])

    def test_free_rerank_reorders_fused_results_and_original_page_links(self):
        with patch("model_api.post_json", side_effect=self.provider):
            sources = search([document("a cat", "a dog")], ("cat", "dog"), 2, self.remote)
        self.assertEqual([s["page"] for s in sources], [2, 1])
        self.assertEqual(self.calls[-1]["documents"], ["a cat", "a dog"])
        self.assertEqual(self.calls[-1]["query"], "cat\ndog")
        self.assertTrue(all(s["file"] == "a.pdf" for s in sources))

    def test_bad_rerank_response_and_timeout_keep_existing_order(self):
        bad = [{"results": [{"index": 0, "relevance_score": 0.1}] * 2},
               {"results": [{"index": 0, "relevance_score": 0.1},
                            {"index": 1, "relevance_score": float("nan")}]},
               {"results": []}, ProviderError("timeout")]
        with patch("model_api.post_json", side_effect=bad) as post, self.assertLogs("model_api"):
            for _ in range(len(bad) + 1):
                self.assertEqual(self.remote.rerank("pets", ["a", "b"]), [0, 1])
            self.assertEqual(post.call_count, len(bad))

    def test_malformed_embeddings_and_api_failures_fall_back_to_bm25(self):
        pages = document("wild animals", "domestic animals", "sharks")
        expected = search([pages], ("animals",), 5)
        for response in [{"data": []}, {"data": [{"index": 0, "embedding": [1]}]}, None]:
            with patch("model_api.post_json", return_value=response,
                       side_effect=ProviderError("429") if response is None else None), self.assertLogs("model_api"):
                remote = OpenRouterRAG("test")
                try:
                    self.assertEqual(search([pages], ("animals",), 5, remote), expected)
                finally:
                    remote._workers.shutdown()

    def test_index_budget_prioritizes_lexical_hits_and_fills_gaps_on_followup(self):
        pages = document("fish", "bird", "cat")
        with patch("model_api.post_json", side_effect=self.provider), \
                patch("model_api.BATCH", 1), patch("model_api.MAX_BATCHES", 1):
            for _ in range(3):
                search([pages], ("cat",), 5, self.remote)
        batches = [p["input"] for p in self.calls if p.get("input_type") == "passage"]
        self.assertEqual(batches, [["cat"], ["bird"], ["fish"]])



class ChatPipelineTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = Settings(root / "pdfs", root / "papers.txt", root / "events.db",
                                 "test", "", "", openrouter_key="test")
        self.library = Library(self.settings.pdf_dir, Mock())
        self.flow = Research(self.settings, self.library, Mock())
        self.addCleanup(self.flow.remote._workers.shutdown)

    def test_followup_runs_all_three_queries_and_only_selected_pdf(self):
        self.library.get = Mock(return_value=document("A cat", "A dog"))
        self.library.entries = Mock(side_effect=AssertionError("other papers should not be read"))
        question = "А как это определяли?"
        with patch.object(self.flow, "_chat", side_effect=[
            '{"intent":"article","queries":["How did they detect dogs?", "dog identification", "extra"]}',
            "По следам [1].",
        ]) as chat, patch.object(self.flow.remote, "embed", return_value=({}, [])) as embed:
            result = self.flow.ask(question, "thread", "a.pdf", (("Какое животное?", "Собака."),))
        self.assertIn("Собака", chat.call_args_list[0].args[0][-1]["content"])
        self.assertEqual(embed.call_args.args[1], (question, "How did they detect dogs?", "dog identification"))
        self.assertEqual(result["sources"][0]["page"], 2)
        self.assertIn("page 2", chat.call_args.args[0][-1]["content"])

    def test_no_remote_index_for_other_intents_unscoped_search_or_disabled_feature(self):
        self.library.get = Mock(return_value=document("A cat", "A dog"))
        self.library.entries = Mock(return_value=[document("A cat", "A dog")])
        offline = Research(replace(self.settings, remote_rag=False), self.library, Mock())
        with patch("model_api.post_json") as retrieve, patch.object(Research, "_chat", return_value="OK"):
            self.assertFalse(self.flow.ask("Привет!", "thread", "a.pdf")["sources"])
            self.assertTrue(self.flow.ask("dog", "thread")["sources"])
            self.assertTrue(offline.ask("Find a dog in this paper", "thread", "a.pdf")["sources"])
            retrieve.assert_not_called()

    def test_rewrites_are_bounded_and_deduplicated(self):
        self.assertEqual(search_queries("What is BERT?", ("what   is bert", "BERT", "MLM", "extra")),
                         ("What is BERT?", "BERT", "MLM"))

    def test_disclosure_only_when_remote_search_enabled(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Article text")
            pdf.save(self.settings.pdf_dir / "a.pdf")
        for active in (False, True):
            client = create_app(replace(self.settings, remote_rag=active)).test_client()
            with patch("model_api.post_json") as post:
                response = client.get("/assistant/a.pdf")
                self.assertEqual(response.status_code, 200)
                self.assertEqual("текст этой статьи передаётся" in response.get_data(as_text=True), active)
                post.assert_not_called()
