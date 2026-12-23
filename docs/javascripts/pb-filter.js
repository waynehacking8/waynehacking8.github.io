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
    if (leaveArticle) leaveArticle.abort();
    normalizeMediaUrls(newMain, url);
    if (window.MathJax && typeof window.MathJax.typesetClear === "function") {
      window.MathJax.typesetClear([curMain]);
    }
    curMain.replaceWith(newMain);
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
        var heading = document.querySelector(".pb-page-title, .pb-post-title");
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

  /* The bar at the top of a post: it names the section on screen, its rule fills with the
     reading progress, and it folds out the contents. */
  var leaveArticle = null;
  function initBar() {
    if (leaveArticle) leaveArticle.abort();
    var bar = document.querySelector(".pb-bar");
    if (!bar) return;
    leaveArticle = new AbortController();
    var on = { signal: leaveArticle.signal, passive: true };
    var box = bar.querySelector("details");
    var number = bar.querySelector(".pb-bar__n");
    var title = bar.querySelector(".pb-bar__t");
    var end = document.querySelector(".pb-series, .pb-post-meta");
    var parts = Array.from(box.querySelectorAll('a[href^="#"]')).map(function (link) {
      var top = link.closest(".pb-bar__box > ol > li").firstElementChild;
      return { link: link, section: top, heading: document.getElementById(decodeHash(link.hash)) };
    }).filter(function (part) { return part.heading; });
    var sections = Array.from(new Set(parts.map(function (part) { return part.section; })));
    var current;
    function update() {
      var line = bar.offsetHeight + 0.3 * window.innerHeight, now = null;
      parts.forEach(function (part) { if (part.heading.getBoundingClientRect().top <= line) now = part; });
      /* a stuck bar reports the scroll position as its own, so measure what stands above it */
      var from = bar.previousElementSibling.getBoundingClientRect().bottom + window.scrollY;
      var to = end.getBoundingClientRect().top + window.scrollY - window.innerHeight;
      bar.style.setProperty("--read", Math.min(1, Math.max(0, (window.scrollY - from) / Math.max(1, to - from))).toFixed(4));
      bar.classList.toggle("is-stuck", bar.getBoundingClientRect().top <= 0);
      if (now === current) return;
      current = now;
      parts.forEach(function (part) {
        part.link.classList.toggle("pb-toc-active", part === now);
        if (part === now) part.link.setAttribute("aria-current", "location");
        else part.link.removeAttribute("aria-current");
      });
      /* a title that brings its own number keeps it */
      var text = now ? now.section.textContent.trim() : "Contents";
      number.textContent = now && !/^\d/.test(text) ? String(sections.indexOf(now.section) + 1).padStart(2, "0") : "";
      title.textContent = text;
    }
    var pending = false;
    function queue() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; update(); });
    }
    window.addEventListener("scroll", queue, on);
    window.addEventListener("resize", queue, on);
    document.addEventListener("click", function (e) {
      if (box.open && (!box.contains(e.target) || e.target.closest("a"))) box.open = false;
    }, on);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && box.open) { box.open = false; box.firstElementChild.focus(); }
    }, on);
    update();
  }

  /* Figures and tables below the fold ease in once, when the reader reaches them. */
  function initReveal() {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        seen.unobserve(entry.target);
        entry.target.classList.remove("pb-await");
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    document.querySelectorAll(".pb-main--post > :is(figure, .md-typeset__scrollwrap), .pb-main--post > p > img").forEach(function (el) {
      if (el.getBoundingClientRect().top < window.innerHeight) return;
      el.classList.add("pb-ease", "pb-await");
      seen.observe(el);
    });
  }

  function initClimb() {
    var climb = document.querySelector("[data-climb]");
    if (!climb || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    /* the first screen lies under the name row and starts at the top edge of the page */
    function fit() {
      climb.style.marginTop = "0";
      climb.style.marginTop = -(climb.getBoundingClientRect().top + window.scrollY) + "px";
    }
    climb.classList.add("is-live");
    fit();
    window.addEventListener("resize", fit, { signal: leaveArticle.signal });
    import(climb.dataset.climb).then(function (scene) { return scene.mount(climb); }).catch(function (error) {
      console.warn(error);
      climb.classList.remove("is-live");
      climb.style.marginTop = "";
    });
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
    initBar();
    initClimb();
    renderMath(document.querySelector(".pb-main"));
    breakLongCode(document);
    labelTables(document);
    initReveal();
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
    big.classList.toggle("pb-diagram", img.classList.contains("pb-diagram"));  // keep the padding
    box.showModal();
  }
  document.addEventListener("click", function (e) {
    var img = e.target.closest && e.target.closest(".md-content .md-typeset img");
    if (!img || img.closest("a") || img.naturalWidth < 200) return;
    e.preventDefault();
    open(img);
  });
})();
