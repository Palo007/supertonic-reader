/* "Read this article" - runs ONCE in the page's top frame, injected by the
 * service worker right after Readability.js, and answers with the article.
 *
 * Readability works on a CLONE of the document, so the real page is never
 * changed. To find the article again on the real page, every element of the
 * clone is tagged with its index first: the clone and the live body list
 * their elements in the same order, and Readability keeps attributes when it
 * renames a tag. The article's tagged elements then name live elements, and
 * the span from the first to the last of them becomes the page selection -
 * which is what paint.js follows, so the words light up in place.
 *
 * The last expression is the answer executeScript hands back.
 */
(() => {
  const ATTR = "data-supertonic-i";
  const MIN_CHARS = 200;
  const BLOCK = new Set([
    "ADDRESS", "ARTICLE", "ASIDE", "BLOCKQUOTE", "DD", "DIV", "DL", "DT",
    "FIGCAPTION", "FIGURE", "FOOTER", "H1", "H2", "H3", "H4", "H5", "H6",
    "HEADER", "HR", "LI", "MAIN", "OL", "P", "PRE", "SECTION", "TABLE",
    "TD", "TH", "TR", "UL",
  ]);
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "SVG", "BUTTON", "SELECT"]);

  /* The words of *root* with paragraph breaks kept - textContent alone runs
   * a heading straight into the first sentence under it. */
  function blockText(root) {
    const out = [];
    (function walk(node) {
      if (node.nodeType === Node.TEXT_NODE) {
        out.push(node.nodeValue.replace(/\s+/g, " "));
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const tag = node.tagName.toUpperCase();
      if (SKIP.has(tag)) return;
      if (tag === "BR") {
        out.push("\n");
        return;
      }
      const block = BLOCK.has(tag);
      if (block) out.push("\n\n");
      for (let child = node.firstChild; child; child = child.nextSibling) walk(child);
      if (block) out.push("\n\n");
    })(root);
    return out
      .join("")
      .split("\n")
      .map((line) => line.replace(/ +/g, " ").trim())
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  /* A heading that starts the back matter: nothing under it is worth hearing. */
  const STOP_HEADING = /^(references|notes|footnotes|citations|sources|bibliography|see also|external links|further reading|zdroje|referencie|poznámky|pozri aj|externé odkazy|literatúra)$/i;

  /* Tables, footnote marks, formulas, and the reference lists Readability
   * keeps after it has already thrown their heading away. */
  const DROP_CLASSES = [
    "mw-editsection", "references", "reflist", "refbegin", "mw-references-wrap",
    "footnotes", "navbox", "sistersitebox", "hatnote", "noprint",
  ];
  const DROP = ["table", "sup", "math", "[role='math']", "[role='note']"]
    .concat(DROP_CLASSES.map((c) => "." + c))
    .join(", ");

  /* Cut what reads badly aloud, in place, so the text and the card's HTML
   * still say the same words: data tables (a Wikipedia infobox is read as
   * "Coordinates 50 05 11 N"), footnote marks, and the back matter. */
  function prune(root) {
    root.querySelectorAll(DROP).forEach((el) => el.remove());
    const headings = root.querySelectorAll("h1, h2, h3");
    for (const h of headings) {
      if (!STOP_HEADING.test(h.textContent.replace(/\[.*?\]/g, "").trim())) continue;
      // Everything from this heading to the end of the article goes.
      const cut = root.ownerDocument.createRange();
      cut.setStartBefore(h);
      cut.setEndAfter(root.lastChild);
      cut.deleteContents();
      break;
    }
  }

  function norm(s) {
    return (s || "").replace(/\s+/g, " ").trim().toLowerCase();
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  }

  /* One Range from the start of the first element to the end of whichever
   * element ends last. The highest index is not always that: an element can
   * sit inside an earlier one that runs on past it. */
  function spanRange(elements) {
    let first = null;
    let last = null;
    for (const el of elements) {
      if (!el.isConnected || !norm(el.textContent)) continue;
      if (!first) first = el;
      if (!last) {
        last = el;
        continue;
      }
      if (el === last) continue;
      const pos = last.compareDocumentPosition(el);
      if (pos & Node.DOCUMENT_POSITION_CONTAINS) {
        last = el;
      } else if (pos & Node.DOCUMENT_POSITION_FOLLOWING && !(pos & Node.DOCUMENT_POSITION_CONTAINED_BY)) {
        last = el;
      }
    }
    if (!first || !last) return null;
    const range = document.createRange();
    range.setStartBefore(first);
    range.setEndAfter(last);
    return { range, first };
  }

  function select(range, first) {
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    const box = first.getBoundingClientRect();
    if (box.bottom < 0 || box.top > window.innerHeight) {
      first.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function fromSelection() {
    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0 || sel.isCollapsed) return null;
    const text = sel.toString().trim();
    if (!text) return null;
    const holder = document.createElement("div");
    holder.appendChild(sel.getRangeAt(0).cloneContents());
    return {
      ok: true, source: "selection", selected: true, text,
      html: holder.innerHTML, title: document.title || "", url: location.href,
    };
  }

  function fromArticle() {
    if (typeof Readability !== "function" || !document.body) return null;
    const live = Array.from(document.body.getElementsByTagName("*"));
    const clone = document.cloneNode(true);
    const cloned = clone.body ? Array.from(clone.body.getElementsByTagName("*")) : [];
    const mapped = cloned.length === live.length;
    if (mapped) cloned.forEach((el, i) => el.setAttribute(ATTR, String(i)));

    const article = new Readability(clone, {
      serializer: (el) => el,
      // Readability strips every class; these must survive for prune().
      classesToPreserve: DROP_CLASSES,
    }).parse();
    if (!article || !article.content) return null;
    const content = article.content;
    prune(content);

    let text = blockText(content);
    if (text.length < MIN_CHARS) return null;

    // Readability's title is often the <title>, site name and all ("Story |
    // Paper"). The page's own heading is what the eye sees, so it wins when
    // it is a part of that title.
    let title = (article.title || "").trim();
    const h1 = document.querySelector("h1");
    const h1Text = h1 ? h1.textContent.replace(/\s+/g, " ").trim() : "";
    if (h1Text && norm(title).includes(norm(h1Text))) title = h1Text;
    let html = content.innerHTML;
    if (title && !norm(text).startsWith(norm(title))) {
      text = title + "\n\n" + text;
      html = "<h1>" + escapeHtml(title) + "</h1>" + html;
    }
    // The tags were ours; the card's shape must not carry them.
    html = html.replace(/ data-supertonic-i="\d+"/g, "");

    let selected = false;
    if (mapped) {
      const tagged = content.querySelectorAll("[" + ATTR + "]");
      const els = [];
      for (const el of tagged) {
        const liveEl = live[Number(el.getAttribute(ATTR))];
        if (liveEl) els.push(liveEl);
      }
      const span = spanRange(els);
      if (span) {
        select(span.range, span.first);
        selected = true;
      }
    }
    return { ok: true, source: "article", selected, text, html, title, url: location.href };
  }

  try {
    return (
      fromArticle() ||
      fromSelection() || {
        ok: false,
        reason: "No article found on this page. Select the text you want and try again.",
      }
    );
  } catch (err) {
    console.error("[supertonic] read article", err);
    return fromSelection() || { ok: false, reason: "Could not read this page: " + err.message };
  }
})();
