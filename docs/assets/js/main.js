/* CLEAR project page — interactive results gallery, tables, lightbox. */
(function () {
  "use strict";

  /* ------------------------------------------------------------------ *
   * Data
   * ------------------------------------------------------------------ */

  var GALLERY_METHODS = [
    { key: "input", label: "Input" },
    { key: "gt", label: "Ground Truth" },
    { key: "ours", label: "CLEAR (Ours)", ours: true },
    { key: "dai", label: "DAI" },
    { key: "windowseat", label: "WindowSeat" },
    { key: "dsit", label: "DSIT" },
    { key: "rdnet", label: "RDNet" },
    { key: "robustsirr", label: "RobustSIRR" },
    { key: "rrw", label: "RRW" },
    { key: "dsrnet", label: "DSRNet" },
    { key: "reflection", label: "CLEAR Reflection Layer", ours: true }
  ];

  var SCENES = [
    { slug: "nature_3_85", label: "Nature #3_85" },
    { slug: "nature_3_134", label: "Nature #3_134" },
    { slug: "sir2_postcard_167", label: "SIR2 Postcard #167" },
    { slug: "sir2_postcard_138", label: "SIR2 Postcard #138" },
    { slug: "sir2_wild_79", label: "SIR2 WildScene #79" },
    { slug: "sir2_solid_151", label: "SIR2 SolidObject #151" }
  ];

  var METHODS = ["RobustSIRR", "RRW", "DSIT", "DSRNet", "RDNet", "DAI", "WindowSeat", "Ours"];

  // Table 1 of the paper. `up: true` means higher is better.
  var TABLE1 = [
    {
      name: "Nature", size: "20",
      rows: [
        { m: "PSNR ↑", up: true, v: [20.84, 25.64, 26.24, 21.06, 25.91, 27.05, 27.00, 26.45] },
        { m: "SSIM ↑", up: true, v: [0.766, 0.832, 0.831, 0.799, 0.832, 0.846, 0.839, 0.867] },
        { m: "LPIPS ↓", up: false, v: [0.229, 0.178, 0.190, 0.194, 0.173, 0.212, 0.208, 0.126] },
        { m: "MANIQA ↑", up: true, v: [0.481, 0.457, 0.461, 0.483, 0.478, 0.446, 0.464, 0.516] },
        { m: "QUALICLIP ↑", up: true, v: [0.720, 0.708, 0.715, 0.716, 0.707, 0.663, 0.657, 0.721] }
      ]
    },
    {
      name: "SIR2", size: "500",
      rows: [
        { m: "PSNR ↑", up: true, v: [22.10, 25.19, 25.48, 24.48, 26.01, 27.31, 27.57, 27.71] },
        { m: "SSIM ↑", up: true, v: [0.874, 0.904, 0.916, 0.911, 0.917, 0.931, 0.913, 0.934] },
        { m: "LPIPS ↓", up: false, v: [0.172, 0.141, 0.122, 0.128, 0.122, 0.110, 0.119, 0.092] },
        { m: "MANIQA ↑", up: true, v: [0.497, 0.479, 0.505, 0.511, 0.512, 0.487, 0.470, 0.513] },
        { m: "QUALICLIP ↑", up: true, v: [0.643, 0.632, 0.657, 0.669, 0.662, 0.658, 0.600, 0.679] }
      ]
    },
    {
      name: "Real20", size: "20",
      rows: [
        { m: "PSNR ↑", up: true, v: [21.54, 22.59, 23.66, 21.23, 23.04, 25.23, 24.30, 23.74] },
        { m: "SSIM ↑", up: true, v: [0.778, 0.795, 0.804, 0.772, 0.815, 0.840, 0.797, 0.824] },
        { m: "LPIPS ↓", up: false, v: [0.207, 0.198, 0.172, 0.210, 0.178, 0.161, 0.198, 0.160] },
        { m: "MANIQA ↑", up: true, v: [0.461, 0.450, 0.475, 0.464, 0.480, 0.440, 0.443, 0.483] },
        { m: "QUALICLIP ↑", up: true, v: [0.677, 0.665, 0.694, 0.719, 0.684, 0.672, 0.635, 0.729] }
      ]
    },
    {
      name: "DRR-C", size: "200",
      rows: [
        { m: "PSNR ↑", up: true, v: [20.44, 21.14, 21.41, 20.38, 21.65, 23.83, 22.64, 25.02] },
        { m: "SSIM ↑", up: true, v: [0.725, 0.731, 0.718, 0.736, 0.730, 0.840, 0.709, 0.919] },
        { m: "LPIPS ↓", up: false, v: [0.277, 0.274, 0.280, 0.213, 0.272, 0.170, 0.292, 0.117] },
        { m: "MANIQA ↑", up: true, v: [0.458, 0.446, 0.470, 0.480, 0.473, 0.451, 0.466, 0.490] },
        { m: "QUALICLIP ↑", up: true, v: [0.739, 0.726, 0.732, 0.744, 0.740, 0.746, 0.726, 0.782] }
      ]
    },
    {
      name: "DRR-S", size: "200",
      rows: [
        { m: "PSNR ↑", up: true, v: [19.79, 22.17, 22.70, 20.71, 23.17, 27.21, 25.79, 28.35] },
        { m: "SSIM ↑", up: true, v: [0.775, 0.794, 0.802, 0.802, 0.808, 0.901, 0.811, 0.942] },
        { m: "LPIPS ↓", up: false, v: [0.246, 0.228, 0.224, 0.214, 0.217, 0.119, 0.215, 0.080] },
        { m: "MANIQA ↑", up: true, v: [0.520, 0.484, 0.508, 0.524, 0.514, 0.497, 0.496, 0.553] },
        { m: "QUALICLIP ↑", up: true, v: [0.723, 0.706, 0.723, 0.726, 0.726, 0.728, 0.711, 0.731] }
      ]
    },
    {
      name: "OpenRR-1k", size: "100",
      rows: [
        { m: "PSNR ↑", up: true, v: [22.15, 23.83, 24.48, 20.65, 23.73, 25.27, 25.58, 28.27] },
        { m: "SSIM ↑", up: true, v: [0.831, 0.833, 0.830, 0.822, 0.833, 0.854, 0.792, 0.950] },
        { m: "LPIPS ↓", up: false, v: [0.197, 0.195, 0.200, 0.203, 0.188, 0.183, 0.218, 0.062] },
        { m: "MANIQA ↑", up: true, v: [0.456, 0.432, 0.456, 0.449, 0.458, 0.438, 0.453, 0.470] },
        { m: "QUALICLIP ↑", up: true, v: [0.724, 0.695, 0.715, 0.715, 0.723, 0.709, 0.714, 0.742] }
      ]
    },
    {
      name: "Average", size: "1,040",
      rows: [
        { m: "PSNR ↑", up: true, v: [21.14, 23.43, 23.99, 21.42, 23.92, 25.98, 25.48, 26.59] },
        { m: "SSIM ↑", up: true, v: [0.791, 0.815, 0.817, 0.809, 0.822, 0.869, 0.810, 0.906] },
        { m: "LPIPS ↓", up: false, v: [0.221, 0.202, 0.198, 0.201, 0.192, 0.159, 0.208, 0.106] },
        { m: "MANIQA ↑", up: true, v: [0.479, 0.458, 0.479, 0.485, 0.486, 0.460, 0.465, 0.504] },
        { m: "QUALICLIP ↑", up: true, v: [0.704, 0.689, 0.706, 0.714, 0.707, 0.696, 0.674, 0.731] }
      ]
    }
  ];

  /* ------------------------------------------------------------------ *
   * Table 1
   * ------------------------------------------------------------------ */

  function markExtremes(values, up) {
    var order = values.map(function (v, i) { return { v: v, i: i }; });
    order.sort(function (a, b) { return up ? b.v - a.v : a.v - b.v; });
    var best = order[0].v;
    var second = order[1].v;
    return values.map(function (v) {
      if (v === best) return "b";
      if (v === second) return "u";
      return "";
    });
  }

  /* PSNR is reported with 2 decimals, the other metrics with 3. */
  function formatValue(metric, value) {
    var decimals = metric.indexOf("PSNR") === 0 ? 2 : 3;
    return value.toFixed(decimals);
  }

  function buildTable() {
    var body = document.getElementById("tableMainBody");
    if (!body) return;
    var html = "";
    TABLE1.forEach(function (ds) {
      html += '<tr class="ds-row"><td colspan="10">' + ds.name + ' <span style="font-weight:400;color:#999">(' + ds.size + " images)</span></td></tr>";
      ds.rows.forEach(function (row) {
        var marks = markExtremes(row.v, row.up);
        html += '<tr><td class="left"></td><td class="left">' + row.m + "</td>";
        row.v.forEach(function (v, i) {
          var cls = i === row.v.length - 1 ? ' class="ours"' : "";
          var txt = formatValue(row.m, v);
          if (marks[i] === "b") txt = "<b>" + txt + "</b>";
          else if (marks[i] === "u") txt = "<u>" + txt + "</u>";
          html += '<td' + cls + ">" + txt + "</td>";
        });
        html += "</tr>";
      });
    });
    body.innerHTML = html;
  }

  /* ------------------------------------------------------------------ *
   * Gallery
   * ------------------------------------------------------------------ */

  var currentScene = 0;
  var currentMethod = "ours";

  function sceneDir(slug) { return "assets/figures/comparison/" + slug + "/"; }

  function methodByKey(key) {
    for (var i = 0; i < GALLERY_METHODS.length; i++) {
      if (GALLERY_METHODS[i].key === key) return GALLERY_METHODS[i];
    }
    return GALLERY_METHODS[0];
  }

  function buildSceneTabs() {
    var tabs = document.getElementById("sceneTabs");
    if (!tabs) return;
    tabs.innerHTML = SCENES.map(function (s, i) {
      return '<button type="button" class="scene-tab' + (i === 0 ? " active" : "") + '" data-i="' + i + '">' + s.label + "</button>";
    }).join("");
    tabs.addEventListener("click", function (e) {
      var btn = e.target.closest(".scene-tab");
      if (!btn) return;
      currentScene = parseInt(btn.dataset.i, 10);
      Array.prototype.forEach.call(tabs.querySelectorAll(".scene-tab"), function (b) {
        b.classList.toggle("active", b === btn);
      });
      renderScene();
    });
  }

  function renderScene() {
    var slug = SCENES[currentScene].slug;
    var dir = sceneDir(slug);

    // the slider compares the input with the selected result
    var sliderInput = document.getElementById("wipeInput");
    if (sliderInput) {
      sliderInput.src = dir + "input.jpg";
      sliderInput.onerror = function () { this.onerror = null; this.style.display = "none"; };
    }

    var grid = document.getElementById("methodGrid");
    grid.innerHTML = GALLERY_METHODS.map(function (m) {
      var label = m.label + (m.ours ? '<span class="tag">Ours</span>' : "");
      // the raw input stands alone; every result is shown next to its input
      // (pre-composited, so a tile is a single symmetric image)
      var src = m.key === "input" ? "input.jpg" : "split_" + m.key + ".jpg";
      // if a composite is ever missing, fall back to the plain result image
      var fallback = ' onerror="this.onerror=null;this.src=\'' + dir + m.key + '.jpg\'"';
      return '<figure class="method-card" data-key="' + m.key + '" data-img="' +
        dir + m.key + '.jpg" data-cap="' + m.label + " — " + SCENES[currentScene].label + '">' +
        '<img src="' + dir + src + '" alt="' + m.label + '"' + fallback + '>' +
        '<div class="overlay">' + label + "</div>" +
        "</figure>";
    }).join("");

    selectMethod(currentMethod);
  }

  /* Delegated handlers — attached once, the grid content is re-rendered. */
  function initGrid() {
    var grid = document.getElementById("methodGrid");
    if (!grid) return;

    grid.addEventListener("click", function (e) {
      var card = e.target.closest(".method-card");
      if (!card) return;
      selectMethod(card.dataset.key);
    });

    grid.addEventListener("dblclick", function (e) {
      var card = e.target.closest(".method-card");
      if (card) openLightbox(card.dataset.key);
    });
  }

  /* Load a method into the slider and highlight it in the grid. */
  function selectMethod(key) {
    currentMethod = key;
    var m = methodByKey(key);
    var dir = sceneDir(SCENES[currentScene].slug);

    var right = document.getElementById("wipeRight");
    if (right) {
      right.src = dir + m.key + ".jpg";
      right.alt = m.label + " output";
      right.onerror = function () { this.onerror = null; this.src = dir + "split_" + m.key + ".jpg"; };
    }
    var label = document.getElementById("wipeLabelRight");
    if (label) label.textContent = m.label;

    var grid = document.getElementById("methodGrid");
    if (grid) {
      Array.prototype.forEach.call(grid.querySelectorAll(".method-card"), function (card) {
        card.classList.toggle("selected", card.dataset.key === m.key);
      });
    }
    if (document.getElementById("lightbox") && !document.getElementById("lightbox").hidden) {
      showComparison(m, dir);
    }
    setWipe(50);
  }

  function stepMethod(delta) {
    var idx = 0;
    for (var i = 0; i < GALLERY_METHODS.length; i++) {
      if (GALLERY_METHODS[i].key === currentMethod) { idx = i; break; }
    }
    var next = (idx + delta + GALLERY_METHODS.length) % GALLERY_METHODS.length;
    selectMethod(GALLERY_METHODS[next].key);
  }

  /* ------------------------------------------------------------------ *
   * Wipe slider
   * ------------------------------------------------------------------ */

  function setWipe(pct) {
    var el = document.getElementById("wipe");
    var overlay = document.getElementById("wipeInput");
    var handle = document.getElementById("wipeHandle");
    if (!el || !overlay || !handle) return;
    pct = Math.max(0, Math.min(100, pct));
    overlay.style.clipPath = "inset(0 " + (100 - pct) + "% 0 0)";
    handle.style.left = pct + "%";
  }

  function initWipe() {
    var el = document.getElementById("wipe");
    if (!el) return;
    var dragging = false;

    function fromEvent(e) {
      var rect = el.getBoundingClientRect();
      var x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
      setWipe((x / rect.width) * 100);
    }

    el.addEventListener("mousedown", function (e) { dragging = true; fromEvent(e); e.preventDefault(); });
    window.addEventListener("mousemove", function (e) { if (dragging) fromEvent(e); });
    window.addEventListener("mouseup", function () { dragging = false; });
    el.addEventListener("touchstart", function (e) { fromEvent(e); }, { passive: true });
    el.addEventListener("touchmove", function (e) { fromEvent(e); e.preventDefault(); }, { passive: false });
  }

  /* ------------------------------------------------------------------ *
   * Lightbox — full-size symmetric input | result comparison
   * ------------------------------------------------------------------ */

  function showComparison(m, dir) {
    var box = document.getElementById("lightbox");
    var wrap = document.getElementById("lightboxFigure");
    var cap = document.getElementById("lightboxCap");
    if (!box || !wrap) return;

    if (m.key === "input") {
      wrap.innerHTML = '<div class="lb-single"><img src="' + dir + 'input.jpg" alt="Input"></div>';
    } else {
      wrap.innerHTML =
        '<div class="lb-split">' +
          '<figure><img src="' + dir + 'input.jpg" alt="Input"><figcaption>Input</figcaption></figure>' +
          '<figure><img src="' + dir + m.key + '.jpg" alt="' + m.label + '"><figcaption>' + m.label + "</figcaption></figure>" +
        "</div>";
    }
    cap.textContent = m.label + " — " + SCENES[currentScene].label +
      "   (← / → to step through the methods, Esc to close)";
  }

  function openLightbox(key) {
    var box = document.getElementById("lightbox");
    if (!box) return;
    selectMethod(key);
    showComparison(methodByKey(key), sceneDir(SCENES[currentScene].slug));
    box.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function initLightbox() {
    var box = document.getElementById("lightbox");
    var close = document.getElementById("lightboxClose");
    if (!box) return;

    function hide() {
      box.hidden = true;
      document.body.style.overflow = "";
    }

    document.addEventListener("keydown", function (e) {
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (e.key === "Escape" && !box.hidden) { hide(); return; }
      if (box.hidden) return;
      if (e.key === "ArrowRight") { stepMethod(1); }
      else if (e.key === "ArrowLeft") { stepMethod(-1); }
    });

    close.addEventListener("click", hide);
    box.addEventListener("click", function (e) {
      if (e.target === box) hide();
    });
  }

  /* ------------------------------------------------------------------ *
   * BibTeX copy
   * ------------------------------------------------------------------ */

  function initCopy() {
    var btn = document.getElementById("copyBib");
    var pre = document.getElementById("bibtex");
    if (!btn || !pre) return;
    btn.addEventListener("click", function () {
      var text = pre.innerText;
      var done = function () {
        btn.textContent = "Copied!";
        btn.classList.add("done");
        setTimeout(function () {
          btn.textContent = "Copy BibTeX";
          btn.classList.remove("done");
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () { fallback(text, done); });
      } else {
        fallback(text, done);
      }
    });
    function fallback(text, done) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); done(); } catch (err) { /* ignore */ }
      document.body.removeChild(ta);
    }
  }

  /* ------------------------------------------------------------------ *
   * Scroll spy
   * ------------------------------------------------------------------ */

  function initScrollSpy() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".toc a"));
    var sections = links
      .map(function (a) { return document.querySelector(a.getAttribute("href")); })
      .filter(Boolean);
    if (!sections.length) return;

    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        links.forEach(function (a) {
          a.classList.toggle("active", a.getAttribute("href") === "#" + entry.target.id);
        });
      });
    }, { rootMargin: "-45% 0px -50% 0px" });

    sections.forEach(function (s) { io.observe(s); });
  }

  /* ------------------------------------------------------------------ *
   * Boot
   * ------------------------------------------------------------------ */

  document.addEventListener("DOMContentLoaded", function () {
    buildTable();
    buildSceneTabs();
    initGrid();
    initWipe();
    initLightbox();
    initCopy();
    initScrollSpy();
    renderScene();
  });
})();
