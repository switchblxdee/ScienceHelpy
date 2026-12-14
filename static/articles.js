"use strict";

const searchForm = document.getElementById("discovery-form");
const pending = document.getElementById("search-pending");
const searchInput = document.getElementById("article-query");
const prefill = new URLSearchParams(location.hash.slice(1)).get("q");
if (prefill && !searchInput.value) {
  searchInput.value = prefill.slice(0, 160);
  searchInput.focus({preventScroll: true});
}
function indicateSearch(active) {
  pending.hidden = !active;
  searchForm.setAttribute("aria-busy", String(active));
  searchForm.querySelector("button").disabled = active;
}
searchForm.addEventListener("submit", () => indicateSearch(true));
for (const example of searchForm.querySelectorAll(".query-examples a")) {
  example.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    searchInput.value = example.textContent;
    indicateSearch(true);
  });
}
window.addEventListener("pageshow", () => indicateSearch(false));

const results = document.getElementById("article-results");
const applyUpdate = document.getElementById("apply-update");
const updateStatus = document.getElementById("update-status");
let count = 10;
let deferred = null;
let imports = 0;

function showResults() {
  const list = results.querySelector("#found-papers");
  if (!list) return;
  const sort = results.querySelector("#sort-papers");
  const more = results.querySelector("#more-results");
  const sections = Array.from(list.querySelectorAll("ol"), group => ({
    group, byYear: Array.from(group.children)
  }));
  function reveal() {
    let index = 0;
    for (const {group} of sections) {
      group.parentElement.hidden = index >= count;
      for (const row of group.children) row.hidden = index++ >= count;
    }
    more.hidden = index <= count;
  }
  function order() {
    for (const {group, byYear} of sections) {
      // The server supplies the full year/citation order on every update.
      const rows = [...byYear];
      if (sort.value === "rank") {
        rows.sort((a, b) => a.dataset.rank - b.dataset.rank);
      } else if (sort.value === "citations") {
        rows.sort((a, b) => b.dataset.citations - a.dataset.citations);
      }
      group.replaceChildren(...rows);
    }
    reveal();
  }
  sort.hidden = false;
  sort.addEventListener("change", () => { count = 10; order(); });
  more.addEventListener("click", () => {
    const firstNew = list.querySelectorAll(".result-group")[count];
    count += 10;
    reveal();
    firstNew?.querySelector("h3 a").focus({preventScroll: true});
  });
  order();
}

function replaceResults(fragment) {
  const sortFocused = document.activeElement?.id === "sort-papers";
  const value = results.querySelector("#sort-papers")?.value;
  results.replaceChildren(fragment);
  const sort = results.querySelector("#sort-papers");
  if (sort && value) sort.value = value;
  showResults();
  if (sortFocused) sort?.focus({preventScroll: true});
  applyUpdate.hidden = true;
  deferred = null;
}

applyUpdate.addEventListener("click", () => {
  if (deferred && !imports) replaceResults(deferred);
});

async function completeSearch() {
  let remaining = results.querySelector("[data-remaining]")?.dataset.remaining;
  while (remaining) {
    const response = await fetch(location.href, {headers: {"X-Article-Update": remaining}});
    if (!response.ok) throw new Error();
    const template = document.createElement("template");
    template.innerHTML = await response.text();
    const next = template.content.querySelector("[data-remaining]")?.dataset.remaining;
    if (next && Number(next) >= Number(remaining)) throw new Error();
    remaining = next;
    // Do not move an article while someone is reading, importing, or using the controls.
    if (imports || deferred || results.querySelector("details[open], .import-status:not([hidden]), .card:focus-within") ||
        (window.scrollY > results.offsetTop && results.querySelector(".card"))) {
      deferred = template.content;
      applyUpdate.hidden = false;
      applyUpdate.disabled = imports > 0;
      if (!remaining) results.querySelector(".search-progress")?.remove();
    } else {
      replaceResults(template.content);
    }
  }
}

async function openPaper(row, button, file) {
  const action = button.dataset.action;
  const actions = row.querySelector(".card-actions");
  if (actions.hasAttribute("aria-busy")) return;
  const status = row.querySelector(".import-status");
  const label = status.querySelector("label");
  const note = status.querySelector("span");
  const controls = actions.querySelectorAll("button");
  const original = button.textContent;
  imports++;
  applyUpdate.disabled = true;
  controls.forEach(control => { control.disabled = true; });
  actions.setAttribute("aria-busy", "true");
  label.hidden = true;
  status.hidden = false;
  note.textContent = file ? tr("Загрузка PDF…") : tr("Ищем и загружаем открытый PDF…");
  button.textContent = tr("Загрузка PDF…");
  try {
    let response;
    if (file) {
      const body = new FormData();
      body.append("pdf", file);
      response = await fetch("/api/papers", {method: "POST", body});
    } else {
      response = await fetch("/api/articles/import", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ticket: actions.dataset.ticket}),
      });
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    const name = encodeURIComponent(result.paper.file);
    const chat = "/assistant/" + name;
    const pdf = "/papers/" + name;
    if (!file) {
      const discuss = document.createElement("a");
      discuss.className = "button primary";
      discuss.href = chat;
      discuss.textContent = tr("Обсудить с ИИ");
      const open = document.createElement("a");
      open.className = "button outline";
      open.target = "_blank";
      open.rel = "noopener";
      open.textContent = tr("Открыть PDF");
      open.href = pdf;
      const source = actions.querySelector(".quiet-link");
      actions.replaceChildren(discuss, open);
      if (source) actions.append(source);
      status.hidden = true;
      if (action === "save") discuss.focus({preventScroll: true});
    }
    if (file || action === "chat") location.assign(chat);
    else if (action === "pdf") location.assign(pdf);
  } catch (error) {
    note.textContent = error.name === "Error" && error.message
      ? error.message : tr("Запрос не удался. Попробуй ещё раз.");
    label.hidden = false;
  } finally {
    button.textContent = original;
    controls.forEach(control => { control.disabled = false; });
    actions.removeAttribute("aria-busy");
    imports--;
    applyUpdate.disabled = imports > 0;
  }
}

results.addEventListener("click", event => {
  const button = event.target.closest("button[data-action]");
  if (button) openPaper(button.closest(".card"), button);
});
results.addEventListener("change", event => {
  const file = event.target.files?.[0];
  if (!file) return;
  const row = event.target.closest(".card");
  event.target.value = "";
  openPaper(row, row.querySelector('[data-action="chat"]'), file);
});

showResults();
completeSearch().catch(() => {
  results.querySelector(".search-progress")?.remove();
  updateStatus.hidden = false;
  updateStatus.textContent = tr("Не удалось обновить выдачу. Повтори поиск.");
});
