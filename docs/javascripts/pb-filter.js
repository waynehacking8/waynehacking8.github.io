/* pbb-style tag filtering and soft navigation.
   Progressive enhancement — all cards are visible without JS. */
(function () {
  /* pbb.sh-style soft navigation (what Astro's ClientRouter does): fetch
     the next page, swap only .pb-main inside document.startViewTransition,
     and name the clicked pill pb-title so it morphs into the incoming
     heading. The sidebar's DOM is never touched, so it cannot move. */
  var routerArmed = false;
  var navigationController = null;
  var pageCache = new Map();

  function getPage(url, signal) {
    var key = url.href;
    if (pageCache.has(key)) return Promise.resolve(pageCache.get(key));
    return fetch(key, { signal: signal, headers: { "X-Requested-With": "fetch" } })
      .then(function (response) {
        if (!response.ok) throw new Error("Navigation failed: " + response.status);
        return response.text();
      })
      .then(function (html) {
        pageCache.set(key, html);
        return html;
      });
  }

  /* DOMParser documents do not inherit the destination page's base URL.
     Resolve media before insertion so a relative `assets/...` URL cannot be
     requested under the page being left during a soft navigation. */
  function normalizeMediaUrls(root, url) {
    root.querySelectorAll("[src]").forEach(function (node) {
      var value = node.getAttribute("src");
      if (!value || /^(?:data:|blob:|javascript:)/i.test(value)) return;
      node.setAttribute("src", new URL(value, url).href);
    });
    root.querySelectorAll("video[poster]").forEach(function (node) {
      var value = node.getAttribute("poster");
      if (!value || /^(?:data:|blob:|javascript:)/i.test(value)) return;
      node.setAttribute("poster", new URL(value, url).href);
    });
  }

  /* A soft navigation swaps only .pb-main, so the MathJax <script> tags in the
     destination's <head> never run when the page we left had no formulas.
     Load them from the fetched document once; MathJax typesets the page itself
     when its startup finishes. */
  var mathLoading = false;
  function loadMath(doc) {
    if (mathLoading || window.MathJax) return;
    var tags = doc.querySelectorAll('head script[src*="mathjax"]');
    if (!tags.length) return;
    mathLoading = true;
    tags.forEach(function (tag) {
      var script = document.createElement("script");
      script.src = new URL(tag.getAttribute("src"), location.href).href;
      ["integrity", "crossorigin"].forEach(function (name) {
        if (tag.hasAttribute(name)) script.setAttribute(name, tag.getAttribute(name));
      });
      script.async = false;  // keep order: the config must run before MathJax itself
      document.head.appendChild(script);
    });
  }

  function renderMath(root) {
    if (!window.MathJax || typeof window.MathJax.typesetPromise !== "function") return;
    window.MathJax.typesetPromise(root ? [root] : undefined).catch(function (error) {
      console.warn("Math rendering failed", error);
    });
  }

  function updateDocument(doc, url) {
    var newMain = doc.querySelector(".pb-main");
    var curMain = document.querySelector(".pb-main");
    if (!newMain || !curMain) return false;
    // Mermaid diagrams render only on a full page load (Material runs them on its own
    // document$ stream, which a .pb-main swap never triggers), so load those pages fully.
    if (newMain.querySelector("pre.mermaid")) return false;
    disconnectArticleToc();
    normalizeMediaUrls(newMain, url);
    if (window.MathJax && typeof window.MathJax.typesetClear === "function") {
      window.MathJax.typesetClear([curMain]);
    }
    curMain.replaceWith(newMain);
    syncSidebarToc(true);
    document.title = doc.title;
    var canonical = document.querySelector('link[rel="canonical"]');
    if (canonical) canonical.href = url.href;
    var description = doc.querySelector('meta[name="description"]');
    var currentDescription = document.querySelector('meta[name="description"]');
    if (description && currentDescription) currentDescription.content = description.content;
    document.body.classList.remove("pb-strip-hidden");
    var hashId = decodeHash(url.hash);
    var target = hashId && document.getElementById(hashId);
    if (target) target.scrollIntoView({ block: "start" });
    else window.scrollTo(0, 0);
    return true;
  }

  function navigate(url, trigger, pushState) {
    if (navigationController) navigationController.abort();
    var controller = new AbortController();
    navigationController = controller;
    document.body.classList.add("pb-is-navigating");
    return getPage(url, controller.signal).then(function (html) {
      var doc = new DOMParser().parseFromString(html, "text/html");
      var swap = function () {
        if (!updateDocument(doc, url)) { location.href = url.href; return; }
        if (pushState) history.pushState({}, "", url.href);
        loadMath(doc);
      };
      var transition;
      if (document.startViewTransition &&
          !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        var title = document.querySelector(".pb-page-title");
        if (title) title.style.viewTransitionName = "none";
        if (trigger) trigger.style.viewTransitionName = "pb-title";
        transition = document.startViewTransition(swap).finished;
      } else {
        swap();
        transition = Promise.resolve();
      }
      return transition.then(function () {
        init();
        var heading = document.querySelector(".pb-page-title");
        if (heading) {
          heading.setAttribute("tabindex", "-1");
          heading.focus({ preventScroll: true });
        }
      });
    }).catch(function (error) {
      if (error.name !== "AbortError") location.href = url.href;
    }).finally(function () {
      if (navigationController === controller) {
        navigationController = null;
        document.body.classList.remove("pb-is-navigating");
      }
    });
  }

  function initRouter() {
    if (routerArmed) return;
    routerArmed = true;
    document.addEventListener("click", function (e) {
      var a = e.target.closest && e.target.closest("a[href]");
      if (a && !a.matches(".pb-nav-link") && !a.closest(".pb-main")) a = null;
      if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0 ||
          a.target || a.hasAttribute("download")) return;
      var url = new URL(a.getAttribute("href"), location.href);
      if (url.origin !== location.origin) return;
      if (url.pathname === location.pathname && url.search === location.search) {
        if (url.hash) return;
        e.preventDefault();
        return;
      }
      e.preventDefault();
      navigate(url, a.matches(".pb-nav-link") ? a : null, true);
    });
    ["pointerover", "focusin"].forEach(function (eventName) {
      document.addEventListener(eventName, function (e) {
        var a = e.target.closest && e.target.closest("a[href]");
        if (a && !a.matches(".pb-nav-link") && !a.closest(".pb-main")) a = null;
        if (!a) return;
        var url = new URL(a.href, location.href);
        if (url.origin === location.origin && url.pathname !== location.pathname &&
            !pageCache.has(url.href)) {
          getPage(url).catch(function () {});
        }
      }, { passive: true });
    });
    window.addEventListener("popstate", function () {
      navigate(new URL(location.href), null, false);
    });
  }

  /* pbb's phone profile strip retracts on scroll-down and returns on
     scroll-up. Bound once to window, so it survives .pb-main swaps. */
  var stripArmed = false;
  var articleTocObserver = null;
  var articleTocScroll = null;
  var articleTocMedia = window.matchMedia("(min-width: 1024px)");
  var articleTocMediaArmed = false;
  var articleTocFit = null;

  /* The profile rail is sticky, so the whole rail must fit the window: a long
     table of contents otherwise runs below the screen and only comes into view
     when the page ends and the rail scrolls up (Wayne, 2026-12-14). The
     desktop TOC box gets the height left under the profile and scrolls inside;
     the active entry is kept in view. */
  function fitDesktopToc(box) {
    var side = document.querySelector(".pb-side");
    if (!box || !side) return;
    var top = parseFloat(getComputedStyle(side).top) || 0;
    var offset = box.getBoundingClientRect().top - side.getBoundingClientRect().top;
    box.style.maxHeight = Math.max(120, window.innerHeight - top - offset - 16) + "px";
  }

  function keepTocLinkInView(box, link) {
    if (!box || !link || box.scrollHeight <= box.clientHeight) return;
    var b = box.getBoundingClientRect();
    var r = link.getBoundingClientRect();
    if (r.top < b.top + 8) box.scrollTop -= b.top + 8 - r.top;
    else if (r.bottom > b.bottom - 8) box.scrollTop += r.bottom - (b.bottom - 8);
  }
  function syncProfileHeight() {
    var profile = document.querySelector(".pb-side");
    if (!profile) return;
    document.documentElement.style.setProperty(
      "--pb-mobile-profile-height",
      profile.offsetHeight + "px"
    );
  }

  function initStrip() {
    /* The sticky label bar uses the rendered profile height just as pbb.sh
       does, so its restored position stays exact across widths and fonts. */
    syncProfileHeight();
    if (stripArmed) return;
    stripArmed = true;
    var last = window.scrollY;
    var ticking = false;
    window.addEventListener("resize", syncProfileHeight);
    window.addEventListener("scroll", function () {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function () {
        var y = window.scrollY;
        var delta = y - last;
        if (window.innerWidth > 1023 || y < 50) {
          document.body.classList.remove("pb-strip-hidden");
        } else if (delta > 5) {
          document.body.classList.add("pb-strip-hidden");
        } else if (delta < -5) {
          document.body.classList.remove("pb-strip-hidden");
        }
        last = y;
        ticking = false;
      });
    }, { passive: true });
  }

  function decodeHash(hash) {
    if (!hash) return "";
    try { return decodeURIComponent(hash.slice(1)); }
    catch (error) { return hash.slice(1); }
  }

  function disconnectArticleToc() {
    if (articleTocObserver) {
      articleTocObserver.disconnect();
      articleTocObserver = null;
    }
    if (articleTocScroll) {
      window.removeEventListener("scroll", articleTocScroll);
      articleTocScroll = null;
    }
    document.querySelectorAll('.pb-article-toc a').forEach(function (link) {
      link.classList.remove("pb-toc-active");
      link.removeAttribute("aria-current");
    });
  }

  function syncSidebarToc(clearWhenMissing) {
    var slot = document.querySelector(".pb-sidebar-toc-slot");
    if (!slot) return;
    var template = document.querySelector(".pb-main > .pb-article-toc-template");
    if (template && (clearWhenMissing || !slot.firstElementChild)) {
      slot.replaceChildren(template.content.firstElementChild.cloneNode(true));
    }
    else if (clearWhenMissing) slot.replaceChildren();
    /* soft navigation keeps the sidebar, so its compact state follows the TOC here */
    var side = slot.closest(".pb-side");
    if (side) side.classList.toggle("pb-side--compact", !!slot.querySelector(".pb-article-toc--desktop"));
    /* and so does the post state, which hides the photo (main.html sets it on a full load) */
    if (side) side.classList.toggle("pb-side--post", !!document.querySelector(".pb-main > .pb-post-title"));
  }

  function initArticleToc() {
    disconnectArticleToc();
    syncSidebarToc(false);
    var toc = articleTocMedia.matches
      ? document.querySelector(".pb-sidebar-toc-slot .pb-article-toc--desktop")
      : document.querySelector(".pb-main .pb-article-toc--mobile");
    if (!toc) return;
    var desktopBox = articleTocMedia.matches ? toc : null;
    if (articleTocFit) window.removeEventListener("resize", articleTocFit);
    articleTocFit = null;
    if (desktopBox) {
      articleTocFit = function () { fitDesktopToc(desktopBox); };
      articleTocFit();
      window.addEventListener("resize", articleTocFit);
      /* the name and CJK web fonts can land after this and change the profile height */
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(articleTocFit);
    }
    var links = toc.querySelectorAll('a[href^="#"]');
    if (!links.length) return;
    var byId = new Map();
    links.forEach(function (link) {
      var id = decodeHash(link.hash);
      if (!byId.has(id)) byId.set(id, []);
      byId.get(id).push(link);
    });
    var headings = Array.from(byId.keys()).map(function (id) {
      return document.getElementById(id);
    }).filter(Boolean);
    var setActive = function (id) {
      links.forEach(function (link) {
        var active = decodeHash(link.hash) === id;
        link.classList.toggle('pb-toc-active', active);
        if (active) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
        if (active) keepTocLinkInView(desktopBox, link);
      });
      /* Only the current section's subsections are listed, so even long posts need no scrolling;
         mark the current entry's list item and its ancestors open. */
      toc.querySelectorAll("li.pb-toc-open").forEach(function (li) { li.classList.remove("pb-toc-open"); });
      var current = toc.querySelector("a.pb-toc-active");
      for (var li = current && current.parentElement; li && toc.contains(li); li = li.parentElement) {
        if (li.tagName === "LI") li.classList.add("pb-toc-open");
      }
      if (current) keepTocLinkInView(desktopBox, current);
    };
    if (headings[0]) setActive(headings[0].id);
    if (!headings.length || typeof IntersectionObserver === "undefined") return;
    var update = function () {
      var current = headings[0];
      headings.forEach(function (heading) {
        if (heading.getBoundingClientRect().top <= 150) current = heading;
      });
      if (current) setActive(current.id);
    };
    articleTocObserver = new IntersectionObserver(update, { rootMargin: '-120px 0px -65% 0px' });
    headings.forEach(function (heading) { articleTocObserver.observe(heading); });
    /* A jump (scrollbar drag, End key) can carry a heading past the observer's band without
       ever intersecting it, so a scroll listener settles the current section too. */
    var pending = false;
    articleTocScroll = function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; update(); });
    };
    window.addEventListener("scroll", articleTocScroll, { passive: true });
  }

  function initArticleTocMedia() {
    if (articleTocMediaArmed) return;
    articleTocMediaArmed = true;
    articleTocMedia.addEventListener("change", initArticleToc);
  }

  /* On a phone, a table with three or more text-heavy columns squeezes each
     column to a few characters per line, and a wider table runs off screen.
     Label every cell with its column header here; the CSS (max-width: 40em)
     then stacks a data-pb-stack table as one card per row, each cell under its
     label. Small numeric tables that fit keep the grid. */
  function labelTables(root) {
    root.querySelectorAll(".md-typeset table:not([class])").forEach(function (table) {
      if (!table.hasAttribute("data-pb-labelled")) {
        table.setAttribute("data-pb-labelled", "");
        var headRow = table.tHead && table.tHead.rows[table.tHead.rows.length - 1];
        if (!headRow) return;
        var labels = [];
        Array.prototype.forEach.call(headRow.cells, function (th) {
          for (var k = 0; k < (th.colSpan || 1); k++) labels.push(th.textContent.replace(/\s+/g, " ").trim());
        });
        if (labels.length < 2) return;
        var longest = 0;
        var taken = [];  // taken[row][col]: grid slot already filled by a rowspan from above
        Array.prototype.forEach.call(table.tBodies, function (body) {
          Array.prototype.forEach.call(body.rows, function (tr, r) {
            taken[r] = taken[r] || [];
            var col = 0;
            Array.prototype.forEach.call(tr.cells, function (td) {
              while (taken[r][col]) col++;
              if (labels[col]) td.setAttribute("data-label", labels[col]);
              longest = Math.max(longest, td.textContent.trim().length);
              for (var dr = 0; dr < (td.rowSpan || 1); dr++) {
                taken[r + dr] = taken[r + dr] || [];
                for (var dc = 0; dc < (td.colSpan || 1); dc++) taken[r + dr][col + dc] = true;
              }
              col += td.colSpan || 1;
            });
          });
        });
        if (labels.length >= 3 && longest >= 30) table.setAttribute("data-pb-stack", "");
      }
      // Any labelled table that does not fit its column, or squeezes a text or header cell under 5em
      // (a few characters per line), stacks too.
      if (table.hasAttribute("data-pb-stack") || !table.querySelector("td[data-label]")) return;
      var wrap = table.closest(".md-typeset__scrollwrap") || table.parentElement;
      var squeezed = Array.prototype.some.call(table.querySelectorAll("thead th, td[data-label]"), function (td) {
        var cs = getComputedStyle(td);
        var inner = td.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        return inner / parseFloat(cs.fontSize) < 5 && td.textContent.trim().length > 12;
      });
      if (squeezed || table.getBoundingClientRect().width > wrap.clientWidth + 1) table.setAttribute("data-pb-stack", "");
    });
  }

  /* A long path or identifier in inline code may break only after a slash or
     underscore, never in the middle of a word ("claude|md-ablation"). */
  function breakLongCode(root) {
    root.querySelectorAll(".md-typeset :not(pre) > code").forEach(function (code) {
      if (code.hasAttribute("data-pb-wbr") || code.children.length || code.textContent.length < 24) return;
      code.setAttribute("data-pb-wbr", "");
      var parts = code.textContent.split(/(?<=[\/_])/);
      if (parts.length < 2) return;
      code.textContent = "";
      parts.forEach(function (part, i) {
        if (i) code.appendChild(document.createElement("wbr"));
        code.appendChild(document.createTextNode(part));
      });
    });
  }

  function init() {
    initRouter();
    initStrip();
    initArticleTocMedia();
    initArticleToc();
    renderMath(document.querySelector(".pb-main"));
    breakLongCode(document);
    labelTables(document);
    document.querySelectorAll("nav.md-code__nav").forEach(function (nav, index) {
      nav.setAttribute("aria-label", "Code block " + (index + 1) + " actions");
    });
    document.querySelectorAll(".pb-post-image img").forEach(function (img) {
      if (img.dataset.pbFallbackArmed) return;
      img.dataset.pbFallbackArmed = "true";
      var markFailed = function () { img.parentElement.classList.add("pb-image-failed"); };
      img.addEventListener("error", markFailed, { once: true });
      if (img.complete && !img.naturalWidth) markFailed();
    });
    var bar = document.querySelector(".pb-filters");
    if (!bar) return;
    var buttons = bar.querySelectorAll("button[data-tag]");
    var cards = document.querySelectorAll(".pb-pub[data-tags], .pb-post-card[data-tags]");
    if (!buttons.length || !cards.length) return;
    var requested = new URL(location.href).searchParams.getAll("tag");
    buttons.forEach(function (btn) {
      if (requested.indexOf(btn.getAttribute("data-tag")) !== -1) {
        btn.classList.add("active");
      }
      btn.setAttribute("aria-pressed", btn.classList.contains("active"));
      btn.addEventListener("click", function () {
        btn.classList.toggle("active");
        btn.setAttribute("aria-pressed", btn.classList.contains("active"));
        var active = Array.prototype.map.call(
          bar.querySelectorAll("button.active"),
          function (b) { return b.getAttribute("data-tag"); }
        );
        cards.forEach(function (card) {
          var tags = card.getAttribute("data-tags").split(",");
          var show =
            active.length === 0 ||
            active.every(function (t) { return tags.indexOf(t) !== -1; });
          card.classList.toggle("pb-hidden", !show);
        });
        var url = new URL(location.href);
        url.searchParams.delete("tag");
        active.forEach(function (tag) { url.searchParams.append("tag", tag); });
        history.replaceState(history.state, "", url);
      });
    });
    if (requested.length) {
      cards.forEach(function (card) {
        var tags = card.getAttribute("data-tags").split(",");
        card.classList.toggle("pb-hidden", !requested.every(function (tag) {
          return tags.indexOf(tag) !== -1;
        }));
      });
    }
  }
  /* document$ re-emits on every instant-navigation page swap;
     plain DOMContentLoaded only fires on the first full load */
  var resizeTimer = null;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () { labelTables(document); }, 200);
  });
  if (typeof document$ !== "undefined") {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

/* Tap or click a figure in an article to see it full size. One document-level
   listener, so it also covers pages reached by soft navigation. On a phone the
   enlarged image can be pinch-zoomed and scrolled; Esc, the close button or a
   click on the backdrop closes it. */
(function () {
  var box = null;
  function close() { if (box && box.open) box.close(); }
  function open(img) {
    if (!box) {
      box = document.createElement("dialog");
      box.className = "pb-zoom";
      box.innerHTML = '<button type="button" class="pb-zoom-close" aria-label="Close">&times;</button><div class="pb-zoom-scroll"><img alt=""></div>';
      box.addEventListener("click", function (e) {
        if (e.target === box || e.target.classList.contains("pb-zoom-close") || e.target.classList.contains("pb-zoom-scroll")) close();
      });
      document.body.appendChild(box);
    }
    var big = box.querySelector("img");
    big.src = img.currentSrc || img.src;
    big.alt = img.alt || "";
    big.classList.toggle("pb-diagram", img.classList.contains("pb-diagram"));  // keep the white mat
    box.showModal();
  }
  document.addEventListener("click", function (e) {
    var img = e.target.closest && e.target.closest(".md-content .md-typeset img");
    if (!img || img.closest("a") || img.naturalWidth < 200) return;
    e.preventDefault();
    open(img);
  });
})();
