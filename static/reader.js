"use strict";

function setupReader() {
  const view = byId("document-scroll");
  const stack = byId("pdf-pages");
  const sheets = Array.from(stack.children);
  const input = byId("page-number");
  const pdfBase = byId("open-pdf").getAttribute("href");
  const expand = byId("expand-pdf");
  const preview = setupPagePreview();
  const minZoom = 50;
  const maxZoom = 300;
  let zoom = clamp(preference("pdf-zoom", 100), minZoom, maxZoom);
  let saveTimer;
  let current = 0;
  let anchor = null;
  let readingLine = 0;
  let lastWidth = 0;
  let lastHeight = 0;

  // Keep the scroll geometry independent of network timing and raster quality.
  for (const sheet of sheets) {
    const image = sheet.querySelector("img");
    sheet.style.setProperty("--ratio", image.getAttribute("height") / image.getAttribute("width"));
    const url = pdfBase + "/page/" + sheet.dataset.page + ".png";
    const fail = () => {
      if (!image.hasAttribute("src")) return;
      if (image.getAttribute("src") !== url) {
        sheet.dataset.detailFailed = "true";
        image.src = url;
        return;
      }
      image.removeAttribute("src");
      const error = node("p", tr("Не удалось показать страницу. PDF доступен по ссылке «Открыть оригинал»."), "notice");
      const retry = node("button", tr("Повторить"), "button outline");
      retry.type = "button";
      retry.addEventListener("click", () => {
        error.remove();
        image.src = url;
      });
      error.append(" ", retry);
      sheet.append(error);
    };
    image.addEventListener("error", fail);
    if (image.hasAttribute("src") && image.complete && !image.naturalWidth) fail();
  }

  // The reader is the offset parent. Split the gap evenly between adjacent pages.
  const halfGap = parseFloat(getComputedStyle(stack).rowGap) / 2;
  function pageAt(y) {
    let low = 0;
    let high = sheets.length - 1;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (sheets[mid + 1].offsetTop - halfGap <= y) low = mid + 1;
      else high = mid;
    }
    return low;
  }

  let loaded = {first: 0, last: -1, detail: false};
  function loadSheet(index, detail) {
    const sheet = sheets[index];
    if (sheet.querySelector(".notice")) return;
    const image = sheet.querySelector("img");
    const high = detail && !sheet.dataset.detailFailed;
    if (image.hasAttribute("src") && (!high || image.getAttribute("src").endsWith("?quality=high"))) return;
    image.fetchPriority = index + 1 === current ? "high" : "auto";
    image.src = pdfBase + "/page/" + (index + 1) + ".png" + (high ? "?quality=high" : "");
  }

  function loadNearby() {
    // Load one extra page on each side. Drop distant bitmaps on long papers.
    const first = Math.max(0, pageAt(view.scrollTop + halfGap) - 1);
    const last = Math.min(sheets.length - 1, pageAt(view.scrollTop + view.clientHeight - halfGap) + 1);
    const detail = zoom > 100 || stack.clientWidth * devicePixelRatio > 1000;
    if (first === loaded.first && last === loaded.last && detail === loaded.detail) return;
    for (let index = loaded.first; index <= loaded.last; index++) {
      if (index >= first && index <= last) continue;
      sheets[index].querySelector("img").removeAttribute("src");
    }
    loaded = {first, last, detail};
    loadSheet(current - 1, detail);
    for (let index = first; index <= last; index++) {
      if (index + 1 !== current) loadSheet(index, detail);
    }
  }

  // Keep the first sheet at the top even when several pages fit on screen.
  // Leave just enough room at the end for the last sheet to reach the same line.
  function measurePages() {
    readingLine = Math.min(view.clientHeight, sheets[0].offsetHeight) / 2;
    const last = sheets.at(-1);
    last.style.marginBottom = Math.max(0, view.clientHeight - readingLine - last.offsetHeight) + "px";
  }

  function sync() {
    if (!stack.clientWidth) return;
    lastWidth = stack.clientWidth;
    lastHeight = view.clientHeight;
    const position = view.scrollTop + readingLine;
    const index = pageAt(position);
    const sheet = sheets[index];
    anchor = view.scrollTop ? (position - sheet.offsetTop) / sheet.offsetHeight : null;
    if (index + 1 !== current) {
      current = index + 1;
      input.value = current;
      byId("previous-page").disabled = current === 1;
      byId("next-page").disabled = current === sheets.length;
      byId("open-pdf").href = pdfBase + "#page=" + current;
    }
    loadNearby();
  }
  function centerPage(top) {
    view.scrollTo((view.scrollWidth - view.clientWidth) / 2, top);
    sync();
  }
  function openPage(number) {
    const sheet = sheets[number - 1];
    if (!Number.isInteger(number) || !sheet) {
      input.value = current;
      return;
    }
    measurePages();
    centerPage(sheet.offsetTop - Math.max(0, readingLine - sheet.offsetHeight / 2));
    input.value = current;
    view.focus({preventScroll: true});
  }
  byId("page-form").addEventListener("submit", (event) => {
    event.preventDefault();
    openPage(Number(input.value));
  });
  input.addEventListener("change", () => openPage(Number(input.value)));
  byId("previous-page").addEventListener("click", () => openPage(current - 1));
  byId("next-page").addEventListener("click", () => openPage(current + 1));

  function drawZoom() {
    view.style.setProperty("--zoom", zoom + "%");
    byId("zoom-value").value = Math.round(zoom) + "%";
    byId("zoom-out").disabled = zoom <= minZoom;
    byId("zoom-in").disabled = zoom >= maxZoom;
  }
  function setZoom(value, x, y) {
    value = clamp(value, minZoom, maxZoom);
    if (value === zoom) return;
    // Keep the point under the pointer fixed, or the same line in view
    // when using the toolbar. Page gaps do not scale with the document.
    const offset = y === undefined ? readingLine : y - view.getBoundingClientRect().top;
    const sheet = sheets[pageAt(view.scrollTop + offset)];
    const before = sheet.getBoundingClientRect();
    const fraction = (view.scrollTop + offset - sheet.offsetTop) / sheet.offsetHeight;
    const atStart = y === undefined && view.scrollTop === 0;
    zoom = value;
    drawZoom();
    measurePages();
    const top = atStart ? 0 : sheet.offsetTop + fraction * sheet.offsetHeight - (y === undefined ? readingLine : offset);
    if (x === undefined) centerPage(top);
    else {
      const after = sheet.getBoundingClientRect();
      view.scrollTo(view.scrollLeft + after.left + (x - before.left) * after.width / before.width - x, top);
      sync();
    }
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => remember("pdf-zoom", Math.round(zoom)), 180);
  }

  drawZoom();
  view.addEventListener("scroll", () => {
    if (stack.clientWidth === lastWidth && view.clientHeight === lastHeight) sync();
  }, {passive: true});
  function layout() {
    if (!stack.clientWidth || (stack.clientWidth === lastWidth && view.clientHeight === lastHeight)) return;
    const sheet = sheets[current - 1];
    measurePages();
    centerPage(anchor === null ? 0 : sheet.offsetTop + anchor * sheet.offsetHeight - readingLine);
  }
  const resize = new ResizeObserver(layout);
  resize.observe(view);
  resize.observe(stack);
  layout();

  const step = (direction) => setZoom(Math.round(zoom) + direction * 25);
  byId("zoom-out").addEventListener("click", () => step(-1));
  byId("zoom-in").addEventListener("click", () => step(1));
  byId("fit-width").addEventListener("click", () => setZoom(100));
  view.addEventListener("keydown", (event) => {
    if (event.target !== view || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "+" || event.key === "=") step(1);
    else if (event.key === "-") step(-1);
    else if (event.key === "0") setZoom(100);
    else if (event.key === "Enter") preview.show(sheets[current - 1].querySelector("img"));
    else return;
    event.preventDefault();
  });
  bindPageGestures(view, stack, (factor, x, y) => setZoom(zoom * factor, x, y), preview.show);

  function toggleReading() {
    const reading = document.body.classList.toggle("reading");
    const title = reading ? tr("Свернуть PDF") : tr("Развернуть PDF");
    expand.setAttribute("aria-pressed", String(reading));
    expand.setAttribute("aria-label", title);
    expand.title = title;
  }
  expand.addEventListener("click", toggleReading);
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !preview.dialog.open && document.body.classList.contains("reading")) toggleReading();
  });

  return {openPage};
}

// One gesture handler for both the scrolling document and the enlarged sheet.
// A drag, pinch or canceled pointer must never turn into a click on release.
function bindPageGestures(view, content, zoomBy, activate) {
  view.addEventListener("wheel", (event) => {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : 1);
    zoomBy(Math.exp(-delta * .004), event.clientX, event.clientY);
  }, {passive: false});

  const pointers = new Map();
  let moved = false;
  function gesture() {
    const [a, b = a] = pointers.values();
    return {x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2,
            distance: Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY)};
  }
  content.addEventListener("pointerdown", (event) => {
    if (event.target.closest("button") || event.button !== 0 || pointers.size >= 2) return;
    moved = pointers.size > 0;
    pointers.set(event.pointerId, event);
    event.target.setPointerCapture(event.pointerId);
  });
  content.addEventListener("pointermove", (event) => {
    if (!pointers.has(event.pointerId)) return;
    const start = gesture();
    if (!moved && Math.hypot(event.clientX - start.x, event.clientY - start.y) < 5) return;
    moved = true;
    content.classList.add("dragging");
    pointers.set(event.pointerId, event);
    const end = gesture();
    if (start.distance > 0) zoomBy(end.distance / start.distance, start.x, start.y);
    view.scrollBy(start.x - end.x, start.y - end.y);
  });
  content.addEventListener("lostpointercapture", (event) => {
    pointers.delete(event.pointerId);
    if (!pointers.size) content.classList.remove("dragging");
  });
  content.addEventListener("click", (event) => {
    if (moved || event.target.tagName !== "IMG" || event.detail > 1) return;
    activate(event.target, event);
  });
}

// A separate modal keeps the reader's scroll position, zoom and chat intact.
function setupPagePreview() {
  const dialog = byId("page-preview");
  const view = byId("preview-scroll");
  const image = byId("preview-image");
  const smaller = byId("preview-out");
  const larger = byId("preview-in");
  let ratio = 1;
  let mode = "fit";

  function bounds() {
    const width = Math.max(1, view.clientWidth - 24);
    const fit = Math.min(width, Math.max(1, view.clientHeight - 24) * ratio);
    return {width, fit, min: Math.min(fit, width / 2), max: width * 3};
  }

  // Map the selected point from the source sheet to the enlarged page.
  function resize(value, point, x, y) {
    const area = view.getBoundingClientRect();
    x ??= area.left + area.width / 2;
    y ??= area.top + area.height / 2;
    const old = image.getBoundingClientRect();
    const u = point?.u ?? (x - old.left) / old.width;
    const v = point?.v ?? (y - old.top) / old.height;
    const {width, fit, min, max} = bounds();
    mode = value;
    const target = value === "fit" ? fit : value === "width" ? width : clamp(value, min, max);
    image.style.width = target + "px";
    const rect = image.getBoundingClientRect();
    view.scrollBy(rect.left + rect.width * u - x, rect.top + rect.height * v - y);
    byId("preview-zoom").value = Math.round(100 * target / width) + "%";
    smaller.disabled = target <= min;
    larger.disabled = target >= max;
  }
  function show(source, event) {
    if (!source.hasAttribute("src") || dialog.open) return;
    const rect = source.getBoundingClientRect();
    const point = event ? {u: (event.clientX - rect.left) / rect.width, v: (event.clientY - rect.top) / rect.height}
                        : {u: .5, v: .5};
    ratio = rect.width / rect.height;
    image.style.aspectRatio = String(ratio);
    image.alt = source.alt;
    byId("preview-title").textContent = tr("Страница {page} из {count}", {
      page: source.closest(".pdf-sheet").dataset.page, count: workspace.dataset.pages,
    });

    // Show the existing raster immediately, then upgrade it without changing layout.
    const original = source.currentSrc || source.src;
    image.onload = () => {
      image.onload = null;
      if (!original.endsWith("?quality=high")) image.src = original + "?quality=high";
    };
    image.onerror = () => {
      image.onload = image.onerror = null;
      image.src = original;
    };
    image.src = original;
    dialog.showModal();
    const {width, fit} = bounds();
    // Prefer a complete page on tall displays. Otherwise enlarge the clicked
    // area without making a page already at pane width any smaller.
    const size = fit >= Math.max(800, rect.width * 1.25) ? "fit" :
      width >= rect.width * 1.25 ? "width" : rect.width * 1.75;
    resize(size, point);
  }

  const step = (direction) => resize(image.getBoundingClientRect().width + bounds().width * direction / 4);
  smaller.addEventListener("click", () => step(-1));
  larger.addEventListener("click", () => step(1));
  byId("preview-fit").addEventListener("click", () => resize("fit"));
  byId("preview-width").addEventListener("click", () => resize("width"));
  byId("preview-close").addEventListener("click", () => dialog.close());
  view.addEventListener("click", (event) => {
    if (event.target === view) dialog.close();
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "+" || event.key === "=") step(1);
    else if (event.key === "-") step(-1);
    else if (event.key === "0") resize("fit");
    else return;
    event.preventDefault();
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    image.onload = image.onerror = null;
    image.removeAttribute("src");
    image.style.removeProperty("width");
  });
  window.addEventListener("resize", () => {
    if (dialog.open) resize(mode);
  });
  bindPageGestures(view, image, (factor, x, y) => resize(image.getBoundingClientRect().width * factor, null, x, y),
    () => dialog.close());
  return {show, dialog};
}
