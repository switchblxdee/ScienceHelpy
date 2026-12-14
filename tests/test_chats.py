from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pymupdf

from config import Settings
from test_web import article
from web import create_app


class ChatsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.settings = Settings(folder / "pdfs", folder / "papers.txt", folder / "events.sqlite3",
                                 "example", "", "", ollama_model="example")
        self.app = create_app(self.settings)
        self.client = self.app.test_client()
        self.first = "/api/chats/first.pdf"
        self.second = "/api/chats/second.pdf"
        (self.settings.pdf_dir / "first.pdf").write_bytes(article("First paper", "Attention aligns tokens."))
        (self.settings.pdf_dir / "second.pdf").write_bytes(article("Second paper", "Attention guards castles."))

    def test_threads_are_persisted_and_scoped_to_paper_and_browser(self):
        first = self.client.post(self.first).json
        second = self.client.post(self.first).json
        other_article = self.client.post(self.second).json
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual({row["id"] for row in self.client.get(self.first).json},
                         {first["id"], second["id"]})
        self.assertEqual([row["id"] for row in self.client.get(self.second).json], [other_article["id"]])
        self.assertEqual(self.client.get(self.second + "/" + first["id"]).status_code, 404)
        another_browser = self.app.test_client()
        self.assertEqual(another_browser.get(self.first).json, [])
        self.assertEqual(another_browser.get(self.first + "/" + first["id"]).status_code, 404)

        path = self.first + "/" + first["id"]
        with patch("research.Research._route", return_value=(True, "")), patch("research.post_json", return_value={"message": {"content": "Token alignment [1]."}}):
            result = self.client.post(path, json={"question": "How does attention work?", "revision": 0})
        self.assertEqual(result.status_code, 201)
        self.assertEqual(result.json["title"], "How does attention work?")
        self.assertEqual(result.json["turn"]["sources"][0]["file"], "first.pdf")
        self.assertEqual(self.client.post(path, json={
            "question": "Attention", "revision": 0,
        }).status_code, 409)

        reopened = create_app(self.settings).test_client()
        reopened.set_cookie("sciencehelpy_chats", self.client.get_cookie("sciencehelpy_chats").value)
        thread = reopened.get(path).json
        self.assertEqual(thread["turns"], [result.json["turn"]])
        self.assertEqual(reopened.get(self.first + "/" + second["id"]).json["turns"], [])

    def test_follow_up_uses_saved_history_and_only_selected_pdf(self):
        thread = self.client.post(self.first).json
        path = self.first + "/" + thread["id"]
        with patch("research.Research._route", return_value=(True, "")), patch("research.post_json", return_value={"message": {"content": "The saved answer."}}) as model:
            self.client.post(path, json={"question": "Explain attention", "revision": 0})
            next_turn = self.client.post(path, json={"question": "What does attention align?", "revision": 1})
        self.assertEqual(next_turn.status_code, 201)
        payload = model.call_args.args[2]["messages"]
        self.assertEqual(payload[1]["content"], "Explain attention")
        self.assertEqual(payload[2]["content"], "The saved answer.")
        self.assertIn("aligns tokens", payload[-1]["content"])
        self.assertNotIn("castles", payload[-1]["content"])

    def test_assistant_route_and_pdf_pages(self):
        self.assertIn(b"First paper", self.client.get("/assistant").data)
        self.assertIn(b'"/static/assistant.js"', self.client.get("/assistant/first.pdf").data)
        self.assertEqual(self.client.get("/assistant/missing.pdf").status_code, 404)
        page = self.client.get("/papers/first.pdf/page/1.png")
        self.assertEqual(page.mimetype, "image/png")
        self.assertTrue(page.data.startswith(b"\x89PNG"))
        self.assertEqual(self.client.get("/papers/first.pdf/page/2.png").status_code, 404)

    def test_enlarged_preview_is_rendered_from_pdf_and_cached_independently(self):
        url = "/papers/first.pdf/page/1.png"
        normal = self.client.get(url)
        high = self.client.get(url + "?quality=high", headers={"If-None-Match": normal.headers["ETag"]})
        self.assertEqual(high.status_code, 200)
        self.assertEqual(high.mimetype, "image/png")
        # PNG's IHDR contains the actual rendered width and height in pixels.
        original_size = unpack(">II", normal.data[16:24])
        enlarged_size = unpack(">II", high.data[16:24])
        self.assertGreater(enlarged_size[0], original_size[0])
        self.assertGreater(enlarged_size[1], original_size[1])
        self.assertLessEqual(max(enlarged_size), 3200)
        self.assertNotEqual(normal.headers["ETag"], high.headers["ETag"])
        with patch("preview_cache.render_pdf_detail") as render:
            cached = self.client.get(url + "?quality=high", headers={"If-None-Match": high.headers["ETag"]})
            self.assertEqual(cached.status_code, 304)
            render.assert_not_called()
        self.assertEqual(self.client.get(url + "?quality=9999").data, normal.data)
        self.assertEqual(self.client.get("/papers/first.pdf/page/2.png?quality=high").status_code, 404)

    def test_continuous_reader_reserves_mixed_pages_without_fetching_all_images(self):
        with pymupdf.open() as doc:
            doc.new_page(width=400, height=600)
            doc.new_page(width=500, height=720).set_rotation(90)
            doc.new_page(width=900, height=500)
            doc.save(self.settings.pdf_dir / "mixed.pdf")
        with patch("preview_cache.render_pdf_page") as render:
            html = self.client.get("/assistant/mixed.pdf").get_data(as_text=True)
            render.assert_not_called()
        stack = html.split('id="pdf-pages">')[1].split('<footer')[0]
        self.assertEqual(stack.count('class="pdf-sheet"'), 3)
        self.assertIn('width="400" height="600"', stack)
        self.assertIn('width="720" height="500"', stack)
        self.assertIn('width="900" height="500"', stack)
        self.assertEqual(stack.count('src="'), 1)
        self.assertIn('src="/papers/mixed.pdf/page/1.png"', stack)
        self.assertIn('Страница 3 из PDF', stack)
        self.assertEqual(self.client.get("/papers/mixed.pdf/page/3.png").status_code, 200)

    def test_new_chat_only_in_conversation_header_and_shared_preview_for_all_pages(self):
        html = self.client.get("/assistant/first.pdf").get_data(as_text=True)
        sidebar, conversation = html.split('<section id="conversation"')
        self.assertNotIn("Новый чат", sidebar.split('<aside id="threads"')[1])
        self.assertIn('id="new-chat"', conversation.split("</header>")[0])
        self.assertEqual(html.count('id="new-chat"'), 1)
        self.assertEqual(html.count('<dialog id="page-preview"'), 1)
        preview = html.split('<dialog id="page-preview"')[1].split("</dialog>")[0]
        self.assertIn('id="preview-fit"', preview)
        self.assertIn('id="preview-width"', preview)
        self.assertIn('aria-label="Закрыть просмотр"', preview)
        self.assertNotIn('src="', preview)

    def test_assistant_controls_in_both_languages(self):
        url = "/assistant/first.pdf"
        russian = self.client.get(url).get_data(as_text=True)
        self.assertIn('aria-label="Увеличить PDF"', russian)
        self.assertIn('id="collapse-threads"', russian)
        self.assertIn('Скрыть чаты', russian)
        self.assertLess(russian.index('id="pdf-page"'), russian.index('<footer class="document-toolbar">'))
        toolbar = russian.split('<footer class="document-toolbar">')[1].split('</footer>')[0]
        for control in ("document-title", "page-number", "zoom-in", "fit-width", "open-pdf", "expand-pdf"):
            self.assertIn(f'id="{control}"', toolbar)
        self.assertIn('aria-controls="threads"', russian)
        self.assertIn('aria-label="Ширина чата и PDF"', russian)
        self.assertIn('aria-label="Размер поля ввода"', russian)
        self.client.get("/language/en")
        english = self.client.get(url).get_data(as_text=True)
        self.assertIn('aria-label="Zoom in on PDF"', english)
        self.assertIn('Hide chats', english)
        self.assertIn('aria-label="Increase chat text size"', english)
        self.assertIn('aria-label="Question box size"', english)
        self.assertIn('>Fit width</button>', english)
        self.assertIn('title="Enlarge page"', english)
        self.assertIn('aria-label="Close preview"', english)
        self.assertIn('>Fit page</button>', english)

    def test_weekly_discussion_opens_the_imported_paper(self):
        from weekly import WeeklyFeed
        from test_weekly import listing
        from datetime import date

        feed = WeeklyFeed(self.settings.events_db.with_name("weekly-papers.json"))
        with patch("weekly.requests.get") as get:
            get.return_value.json.return_value = [listing("2611.00001", 9, 4)]
            feed.refresh(date(2026, 11, 23))
        with patch("weekly.requests.get") as get:
            response = get.return_value.__enter__.return_value
            response.status_code = 200
            response.iter_content.return_value = [article("A weekly article", "Attention works.")]
            opened = self.client.post("/assistant/from-weekly/2611.00001")
        self.assertEqual(opened.status_code, 303)
        self.assertEqual(opened.location, "/assistant/arxiv-2611_00001.pdf")
        self.assertEqual(self.client.get(opened.location).status_code, 200)
