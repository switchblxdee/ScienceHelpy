"use strict";

// Keep reading preferences local. Private browsing may disable storage.
function preference(name, fallback) {
  try {
    const value = localStorage.getItem("sciencehelpy-" + name);
    if (value !== null && Number.isFinite(Number(value))) return Number(value);
  } catch { /* Use the default. */ }
  return fallback;
}

function remember(name, value) {
  try {
    localStorage.setItem("sciencehelpy-" + name, String(value));
  } catch { /* The controls still work for this session. */ }
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function resizeHandle(handle, start, reset, finish = () => {}) {
  handle.addEventListener("dblclick", reset);
  handle.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    const move = start();
    const drag = (next) => {
      if (next.pointerId !== event.pointerId) return;
      const bottom = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 4;
      move(next.clientX - event.clientX, next.clientY - event.clientY);
      if (bottom) chatScroll.scrollTop = chatScroll.scrollHeight;
    };
    handle.setPointerCapture(event.pointerId);
    handle.classList.add("dragging");
    document.body.style.setProperty("--resize-cursor", getComputedStyle(handle).cursor);
    document.body.classList.add("resizing");
    handle.addEventListener("pointermove", drag);
    handle.addEventListener("lostpointercapture", () => {
      handle.removeEventListener("pointermove", drag);
      handle.classList.remove("dragging");
      document.body.classList.remove("resizing");
      finish();
    }, {once: true});
  });
}

function setupWorkspace() {
  const toggle = byId("toggle-threads");
  const divider = byId("panel-divider");
  const conversation = byId("conversation");
  const doc = byId("document");
  const defaultShare = 42;
  function showThreads(visible) {
    workspace.classList.toggle("hide-threads", !visible);
    toggle.setAttribute("aria-expanded", String(visible));
    toggle.querySelector("span").textContent = visible ? tr("Скрыть чаты") : tr("Показать чаты");
    toggle.title = visible ? tr("Скрыть список чатов") : tr("Показать список чатов");
  }
  showThreads(Boolean(preference("threads", 1)));
  toggle.addEventListener("click", () => {
    const visible = workspace.classList.contains("hide-threads");
    showThreads(visible);
    remember("threads", Number(visible));
  });
  byId("collapse-threads").addEventListener("click", () => {
    if (toggle.offsetWidth) {
      showThreads(false);
      remember("threads", 0);
      toggle.focus({preventScroll: true});
    } else {
      setPanel("conversation");
      document.querySelector('[data-panel="conversation"]').focus({preventScroll: true});
    }
  });

  // Flex weights refer to the space left after the optional sidebar.
  function setShare(share) {
    workspace.style.setProperty("--chat-share", clamp(share, 0, 100));
  }
  setShare(preference("chat-share", defaultShare));
  const available = () => conversation.clientWidth + doc.clientWidth;
  function splitAt(width) {
    const total = available();
    const minChat = parseFloat(getComputedStyle(conversation).minWidth);
    const minPdf = parseFloat(getComputedStyle(doc).minWidth);
    setShare(100 * clamp(width, minChat, total - minPdf) / total);
  }
  function saveShare() {
    remember("chat-share", Number(workspace.style.getPropertyValue("--chat-share")));
  }
  function resetSplit() {
    setShare(defaultShare);
    saveShare();
  }
  resizeHandle(divider, () => {
    const width = conversation.clientWidth;
    return (dx) => splitAt(width + dx);
  }, resetSplit, saveShare);
  divider.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 60 : 16;
    const widths = {ArrowLeft: conversation.clientWidth - step, ArrowRight: conversation.clientWidth + step,
                    Home: 0, End: available()};
    if (event.key === "Enter") return resetSplit();
    if (!Object.hasOwn(widths, event.key)) return;
    event.preventDefault();
    splitAt(widths[event.key]);
    saveShare();
  });
  new ResizeObserver(() => {
    if (!divider.clientWidth) return;
    const percent = (width) => Math.round(100 * width / available());
    divider.setAttribute("aria-valuemin", percent(parseFloat(getComputedStyle(conversation).minWidth)));
    divider.setAttribute("aria-valuemax", 100 - percent(parseFloat(getComputedStyle(doc).minWidth)));
    divider.setAttribute("aria-valuenow", percent(conversation.clientWidth));
  }).observe(conversation);

  let font = clamp(preference("chat-font", 100), 80, 160);
  function setFont(value) {
    const atBottom = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 4;
    font = clamp(value, 80, 160);
    conversation.style.setProperty("--chat-font", font / 100 + "rem");
    byId("chat-size").textContent = font + "%";
    byId("chat-smaller").disabled = font <= 80;
    byId("chat-larger").disabled = font >= 160;
    if (atBottom) chatScroll.scrollTop = chatScroll.scrollHeight;
  }
  setFont(font);
  for (const [id, delta] of [["chat-smaller", -10], ["chat-size", 0], ["chat-larger", 10]]) {
    byId(id).addEventListener("click", () => {
      setFont(delta ? font + delta : 100);
      remember("chat-font", font);
    });
  }
  setupQuestionBox();
}

function setupQuestionBox() {
  const form = byId("ask-form");
  const box = byId("question-box");
  const grip = box.querySelector('[data-edge="n"]');
  const limits = () => {
    const css = getComputedStyle(question);
    return {min: parseFloat(css.minHeight), max: parseFloat(css.maxHeight)};
  };
  function reset() {
    form.classList.remove("wide-field");
    box.style.removeProperty("--field-height");
    box.style.removeProperty("--field-width");
  }
  function space() {
    const css = getComputedStyle(form);
    const full = form.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight);
    return {full, inline: full - byId("send").offsetWidth - parseFloat(css.columnGap)};
  }
  new ResizeObserver(() => {
    if (!form.clientWidth) return;
    const requested = parseFloat(box.style.getPropertyValue("--field-width"));
    form.classList.toggle("wide-field", requested > space().inline);
  }).observe(form);
  function resize(edge) {
    const {min, max} = limits();
    const width = box.offsetWidth;
    const height = box.offsetHeight;
    const {full, inline} = space();
    // Narrow fields are centered. A wider field moves Send to the row below.
    const right = width > inline ? width : (inline + width) / 2;
    return (dx, dy) => {
      if (/[ew]/.test(edge)) {
        const x = right + (edge.includes("e") ? dx : -dx);
        const next = clamp(x > inline ? x : 2 * x - inline, 140, full);
        form.classList.toggle("wide-field", next > inline);
        box.style.setProperty("--field-width", next + "px");
      }
      if (/[ns]/.test(edge)) {
        const next = height + (edge.includes("n") ? -dy : dy);
        box.style.setProperty("--field-height", clamp(next, min, max) + "px");
      }
    };
  }
  for (const handle of box.querySelectorAll("[data-edge]")) {
    resizeHandle(handle, () => resize(handle.dataset.edge), reset);
  }
  grip.addEventListener("keydown", (event) => {
    if (event.key === "Enter") return reset();
    const arrows = {ArrowUp: [0, -16], ArrowDown: [0, 16], ArrowLeft: [-10, 0], ArrowRight: [10, 0]};
    if (!Object.hasOwn(arrows, event.key)) return;
    event.preventDefault();
    resize(arrows[event.key][0] ? "e" : "n")(...arrows[event.key]);
  });
  new ResizeObserver(() => {
    const {min, max} = limits();
    grip.setAttribute("aria-valuemin", min);
    grip.setAttribute("aria-valuemax", Math.round(max));
    grip.setAttribute("aria-valuenow", box.offsetHeight);
  }).observe(box);
}
