"""ScienceHelpy's local web application."""

from dataclasses import asdict
import re
from secrets import token_hex
from threading import Thread
from urllib.parse import quote, urlsplit
from uuid import uuid4

import requests

from flask import Flask, Response, g, jsonify, redirect, render_template, request, send_from_directory, url_for
from itsdangerous import BadData, URLSafeTimedSerializer
from werkzeug.exceptions import NotFound, RequestEntityTooLarge

from application import create_services
from arxiv_import import ArxivNotFound, InvalidReference, arxiv_id, save_arxiv_paper
from chats import ChatConflict, ChatStore
from config import Settings
from discovery import Discovery, Hit, SITES, arxiv_ref, group_titles, normalize
from model_reports import REPORTS, model_query
from paper_access import NoFullText, filename, import_paper
from library import InvalidPDF, MAX_PDF_BYTES
from localization import ENGLISH, language, t
from preview_cache import PreviewCache
from search_spelling import spelling
from weekly import WeeklyFeed, save_weekly_paper


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    library, research, events = create_services(settings)
    feed = WeeklyFeed(settings.events_db.with_name("weekly-papers.json"))
    chats = ChatStore(settings.events_db.with_name("chats.sqlite3"), events)
    previews = PreviewCache(settings.redis_url)
    discovery = Discovery()
    app = Flask(__name__)
    catalog = None
    if settings.postgres_dsn:
        from catalog_store import CatalogStore, STORE_ERRORS
        catalog = CatalogStore(settings.postgres_dsn, settings.views_redis_url)
        app.extensions["catalog"] = catalog
    hosts = ["localhost", "127.0.0.1", "[::1]"]
    if settings.public_url:
        public = urlsplit(settings.public_url)
        if public.scheme not in {"http", "https"} or not public.hostname or public.path or public.query or public.fragment:
            raise ValueError("SCIENCEHELPY_PUBLIC_URL must be an HTTP(S) origin")
        hosts.append(public.hostname)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_PDF_BYTES + 64 * 1024,
        TRUSTED_HOSTS=hosts,
    )

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        return response

    @app.before_request
    def check_origin():
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and origin not in {request.host_url.rstrip("/"), settings.public_url or None}:
                return jsonify(error=t("Запрос с другого сайта отклонён.")), 403

    @app.context_processor
    def locale():
        lang = language()
        return {"lang": lang, "t": t, "ui_strings": ENGLISH if lang == "en" else {}}

    @app.get("/language/<code>")
    def set_language(code):
        if code not in {"ru", "en"}:
            raise NotFound
        target = request.args.get("next", "/")
        if not target.startswith("/") or target.startswith("//") or chr(92) in target or any(ord(c) < 32 for c in target):
            target = "/"
        response = redirect(target)
        response.set_cookie("sciencehelpy_language", code, max_age=365 * 24 * 60 * 60,
                            samesite="Lax", secure=request.is_secure, httponly=True)
        return response

    def chat_owner():
        if "chat_owner" not in g:
            token = request.cookies.get("sciencehelpy_chats", "")
            if not re.fullmatch(r"[a-f0-9]{64}", token):
                token = token_hex(32)
                g.new_chat_owner = True
            g.chat_owner = token
        return g.chat_owner

    @app.after_request
    def chat_headers(response):
        if getattr(g, "new_chat_owner", False):
            response.set_cookie(
                "sciencehelpy_chats", g.chat_owner, max_age=365 * 24 * 60 * 60,
                secure=request.is_secure or settings.public_url.startswith("https://"),
                httponly=True, samesite="Lax",
            )
        if "chat_owner" in g or request.path.startswith("/api/chats/"):
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(_):
        return jsonify(error=t("Размер PDF не должен превышать 25 МБ.")), 413

    @app.get("/")
    def index():
        chat_owner()
        return render_template("index.html", indexed_search=catalog is not None)

    tickets = URLSafeTimedSerializer(token_hex(32), salt="article-import")

    def article_ticket(item):
        return tickets.dumps([item.title, item.url, item.authors, item.doi, item.arxiv, item.pdfs[:3]])

    @app.get("/api/articles/suggestions")
    def report_suggestions():
        query = " ".join(request.args.get("q", "").split())
        if not 2 <= len(query) <= 160 or "\x00" in query:
            return jsonify([])
        links = []
        for paper in discovery.suggestions(query):
            ref = REPORTS.get(paper.arxiv)
            term = ref.subject if ref else paper.title[:160]
            links.append({"title": paper.title, "url": url_for("articles", q=term)})
        return jsonify(links)

    @app.get("/articles")
    def articles():
        query = " ".join(request.args.get("q", "").split())
        source = request.args.get("source", "")
        if source and source not in SITES:
            return jsonify(error=t("Неизвестный источник.")), 400
        if "q" not in request.args:
            return render_template("articles.html", query="", sources=SITES, source=source)
        if not 2 <= len(query) <= 160 or not any(c.isalnum() for c in query) or "\x00" in query:
            return render_template("articles.html", query=query, sources=SITES, source=source,
                                   error=t("Введите от 2 до 160 символов, включая буквы или цифры.")), 400

        exact = request.args.get("exact") == "1"
        checked = spelling(query, exact=exact)
        subject, _ = model_query(checked.text)
        ref = arxiv_ref(query) if source in ("", "arXiv") else ""
        following = request.headers.get("X-Article-Update", 0, type=int)
        known = library.catalog()
        saved_ids = {re.sub(r"v\d+$", "", p.arxiv_id): p.file for p in known if p.arxiv_id}
        saved_files = {p.file for p in known}
        local = []
        if not source or ref:
            term = normalize(subject)
            for paper in known:
                base = re.sub(r"v\d+$", "", paper.arxiv_id)
                if ref:
                    if not base or base != re.sub(r"v\d+$", "", ref):
                        continue
                elif not term or term not in normalize(paper.title) and term not in normalize(paper.authors):
                    continue
                url = "https://arxiv.org/abs/" + base if base else url_for("pdf", name=paper.file)
                local.append(Hit(paper.title, url, paper.authors, arxiv=base, file=paper.file))
        results, failed, more = discovery.page(query, source, local={t("Моя библиотека"): local[:20]} if local else None,
                                               follow=following, wait_all=request.args.get("complete") == "1", exact=exact)

        def saved_file(item):
            saved = item.file or saved_ids.get(item.arxiv)
            if saved:
                return saved
            name = filename(item)
            return name if name in saved_files else None

        links = {name: SITES[name] + quote(subject, safe="") for name in failed}
        template = "article_results.html" if following else "articles.html"
        ranks = {paper.url: rank for rank, paper in enumerate(results)}
        # Sort inside each section, never across different kinds of evidence.
        originals = group_titles(p for p in results if p.original)
        reports = group_titles(p for p in results if p.report and not p.original)
        related = group_titles(p for p in results if not p.report and not p.original)
        sections = [(t("Оригинальные работы"), originals), (t("Технические отчёты"), reports),
                    (t("Статьи по теме") if originals or reports else t("Результаты поиска"), related)]
        sections = [(label, groups) for label, groups in sections if groups]
        html = render_template(template, query=query, sources=SITES, source=source, sections=sections,
                               original_count=len(originals), report_count=sum(p.report for p in results),
                               results=results, ranks=ranks, ticket=article_ticket, saved_file=saved_file, more=more,
                               failed=links, ref=ref, checked=checked, exact=exact)
        return html, 200, {"Cache-Control": "private, no-store", "Vary": "X-Article-Update"}

    @app.post("/api/articles/import")
    def import_article():
        body = request.get_json(silent=True)
        token = body.get("ticket") if isinstance(body, dict) else None
        if not isinstance(token, str) or not 1 <= len(token) <= 16384:
            return jsonify(error=t("Обнови результаты поиска и попробуй снова.")), 400
        try:
            title, url, authors, doi, ref, pdfs = tickets.loads(token, max_age=86400)
        except BadData:
            return jsonify(error=t("Обнови результаты поиска и попробуй снова.")), 400
        try:
            paper, created = import_paper(library, Hit(title, url, authors, doi=doi, arxiv=ref, pdfs=tuple(pdfs)))
        except NoFullText:
            return jsonify(error=t("Не удалось получить открытый PDF. Попробуй ещё раз или выбери файл с устройства.")), 404
        except InvalidPDF as error:
            return jsonify(error=t(str(error))), 422
        return jsonify(paper=asdict(paper), created=created), 201 if created else 200


    @app.get("/api/papers")
    def papers():
        query = request.args.get("q", "").strip()
        if len(query) > 160 or "\x00" in query:
            return jsonify(error=t("Некорректный поисковый запрос.")), 400
        totals = None
        if catalog:
            try:
                if query:
                    names = catalog.find(query)
                    result = [asdict(paper) for name in names if (paper := library.inspect(name))]
                    return jsonify(result), 200, {"X-Catalog-Search": "postgres"}
                totals = catalog.totals()
            except STORE_ERRORS as error:
                app.logger.warning("Catalog fallback: %s", type(error).__name__)
        text = query.casefold()
        records = []
        for paper in library.catalog():
            if text and not any(text in field.casefold() for field in
                                (paper.title, paper.authors, paper.arxiv_id, paper.file)):
                continue
            record = asdict(paper)
            if totals is not None:
                record["views"] = totals.get(paper.file, 0)
            records.append(record)
        return jsonify(records), 200, {"X-Catalog-Search": "local"} if query else {}

    @app.post("/api/papers")
    def upload():
        file = request.files.get("pdf")
        if not file:
            return jsonify(error=t("Выберите PDF для загрузки.")), 400
        try:
            paper, created = library.add(file.stream.read(MAX_PDF_BYTES + 1))
        except InvalidPDF as error:
            return jsonify(error=t(str(error))), 400
        return jsonify(paper=asdict(paper), created=created), 201 if created else 200

    @app.post("/api/arxiv/import")
    def import_arxiv():
        body = request.get_json(silent=True)
        reference = body.get("reference") if isinstance(body, dict) else None
        try:
            identifier = arxiv_id(reference if isinstance(reference, str) else "")
        except InvalidReference:
            return jsonify(error=t("Введите arXiv ID или ссылку на arXiv.")), 400
        try:
            paper, created = save_arxiv_paper(library, identifier)
        except ArxivNotFound:
            return jsonify(error=t("Статья с таким arXiv ID не найдена.")), 404
        except InvalidPDF as error:
            return jsonify(error=t(str(error))), 422
        except requests.RequestException:
            app.logger.warning("Could not download arXiv paper %s", identifier)
            return jsonify(error=t("Не удалось получить PDF с arXiv. Попробуйте ещё раз.")), 502
        return jsonify(paper=asdict(paper), created=created), 201 if created else 200

    @app.get("/api/weekly")
    def weekly():
        return jsonify(feed.read())

    def import_weekly(identifier):
        paper = next((item for item in feed.read().get("papers", [])
                      if item["id"] == identifier), None)
        if paper is None:
            raise NotFound("Статья больше не входит в текущую подборку.")
        return save_weekly_paper(library, paper)

    @app.post("/api/weekly/<identifier>/save")
    def save_paper(identifier):
        try:
            saved, created = import_weekly(identifier)
        except NotFound as error:
            return jsonify(error=t(error.description)), 404
        except (requests.RequestException, ValueError):
            app.logger.warning("Could not import arXiv paper %s", identifier, exc_info=True)
            return jsonify(error=t("Не удалось получить PDF с arXiv. Попробуйте ещё раз.")), 502
        return jsonify(paper=asdict(saved), created=created), 201 if created else 200

    @app.get("/assistant")
    def assistant():
        chat_owner()
        return render_template("assistant_start.html", papers=library.catalog())

    @app.post("/assistant/from-weekly/<identifier>")
    def assistant_weekly(identifier):
        try:
            paper, _ = import_weekly(identifier)
        except NotFound as error:
            return render_template("assistant_start.html", papers=[], error=t(error.description)), 404
        except (requests.RequestException, ValueError):
            return render_template("assistant_start.html", papers=[],
                                   error=t("Не удалось скачать PDF с arXiv. Попробуйте снова из каталога.")), 502
        return redirect(url_for("assistant_paper", name=paper.file), code=303)

    @app.get("/assistant/<name>")
    def assistant_paper(name):
        paper = library.inspect(name)
        if paper is None:
            return render_template("assistant_start.html", papers=[],
                                   error=t("Эта статья больше не доступна.")), 404
        chat_owner()
        if catalog and request.method == "GET":
            try:
                catalog.opened(paper.file)
            except STORE_ERRORS as error:
                app.logger.warning("View not recorded: %s", type(error).__name__)
        return render_template("assistant.html", paper=paper, page_sizes=library.page_sizes(paper),
                               ai_enabled=settings.ai_enabled, hybrid_enabled=settings.hybrid_enabled)

    @app.get("/papers/<name>/page/<int:number>.png")
    def pdf_page(name, number):
        result = library.page_preview(name, number)
        if result is None:
            raise NotFound
        path, revision = result
        detail = request.args.get("quality") == "high"
        etag = revision + ("-detail" if detail else "")
        if request.if_none_match.contains_weak(etag):
            response = Response(status=304)
        else:
            data, cache_status = previews.get(path, number, revision, detail=detail)
            if data is None:
                raise NotFound
            response = Response(data, mimetype="image/png")
            response.headers["X-Preview-Cache"] = cache_status
        response.set_etag(etag)
        response.cache_control.private = True
        response.cache_control.no_cache = True
        return response.make_conditional(request)

    @app.get("/api/chats/<name>")
    def list_chats(name):
        if not library.pdf_path(name):
            return jsonify(error=t("Статья больше не доступна.")), 404
        return jsonify(chats.list(chat_owner(), name))

    @app.post("/api/chats/<name>")
    def new_chat(name):
        if not library.pdf_path(name):
            return jsonify(error=t("Статья больше не доступна.")), 404
        thread = chats.create(chat_owner(), name)
        return jsonify(thread), 201

    @app.get("/api/chats/<name>/<thread_id>")
    def read_chat(name, thread_id):
        thread = chats.get(chat_owner(), name, thread_id)
        if thread is None:
            return jsonify(error=t("Чат не найден.")), 404
        return jsonify(thread)

    @app.post("/api/chats/<name>/<thread_id>")
    def chat_turn(name, thread_id):
        if not library.pdf_path(name):
            return jsonify(error=t("Статья больше не доступна.")), 404
        try:
            body, question = read_question()
        except ValueError as error:
            return jsonify(error=t(str(error))), 400
        owner = chat_owner()
        thread = chats.get(owner, name, thread_id, recent=3)
        if thread is None:
            return jsonify(error=t("Чат не найден.")), 404
        revision = body.get("revision")
        if type(revision) is not int or thread["revision"] != revision:
            return jsonify(error=t("В чате есть новое сообщение. Обновили историю, отправь вопрос снова.")), 409
        history = tuple((turn["question"], turn["answer"][:2500]) for turn in thread["turns"])
        result = research.ask(question, thread_id, name, history)
        reply = {key: result[key] for key in ("answer", "sources", "mode", "warning")}
        try:
            saved = chats.append(owner, name, thread_id, revision, question, reply, question_id=result["question_id"])
        except ChatConflict:
            return jsonify(error=t("В чате есть новое сообщение. Обновили историю, отправь вопрос снова.")), 409
        return jsonify(saved), 201

    @app.get("/papers/<name>")
    def pdf(name):
        if not library.pdf_path(name):
            raise NotFound
        return send_from_directory(library.path.resolve(), name, mimetype="application/pdf")

    @app.post("/api/ask")
    def ask():
        try:
            body, question = read_question()
        except ValueError as error:
            return jsonify(error=t(str(error))), 400
        file = body.get("file")
        if file is not None and (not isinstance(file, str) or not library.pdf_path(file)):
            return jsonify(error=t("Статья больше не доступна.")), 404
        turns = body.get("history", [])
        if not isinstance(turns, list) or len(turns) > 3 or any(
            not isinstance(turn, dict)
            or not isinstance(turn.get("question"), str)
            or not isinstance(turn.get("answer"), str)
            or not 3 <= len(turn["question"]) <= 1500
            or not 1 <= len(turn["answer"]) <= 2500
            for turn in turns
        ):
            return jsonify(error=t("Некорректная история диалога.")), 400
        history = tuple((turn["question"], turn["answer"]) for turn in turns)
        conversation = str(uuid4())
        events.publish("conversationStarted", conversation_id=conversation)
        try:
            result = research.ask(question, conversation, file, history)
            events.publish("answerProvided", conversation_id=conversation,
                           question_id=result["question_id"], mode=result["mode"])
            return jsonify({key: result[key] for key in ("answer", "sources", "mode", "warning")})
        finally:
            events.publish("conversationEnded", conversation_id=conversation)

    return app



def read_question() -> tuple[dict, str]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("question"), str):
        raise ValueError("Введите вопрос.")
    question = body["question"].strip()
    if not 3 <= len(question) <= 1500:
        raise ValueError("Длина вопроса должна быть от 3 до 1500 символов.")
    return body, question


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    feed = WeeklyFeed(settings.events_db.with_name("weekly-papers.json"))
    Thread(target=feed.run, daemon=True, name="weekly-papers").start()
    create_app(settings).run(host="127.0.0.1", port=8000)
