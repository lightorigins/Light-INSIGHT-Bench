(function () {
  "use strict";

  var REPO = "https://github.com/lightorigins/Light-INSIGHT-Bench/tree/main/";
  var VERSIONS = ["v2", "v1"];
  var DATA = null, CACHE = {}, version = location.hash === "#v1" ? "v1" : "v2";
  var sortKey = "avg", sortDesc = true, showScene = false;

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  // Leaf columns in display order. `group` is null for the ones that stand
  // outside the two metric blocks.
  function columns() {
    var cols = [{ id: "method", label: "Method", group: null }];
    DATA.instruction_types.forEach(function (k, i) {
      cols.push({ id: "i:" + k, key: k, block: "instruction", label: k, first: i === 0 });
    });
    DATA.scene_classes.forEach(function (k, i) {
      cols.push({ id: "s:" + k, key: k, block: "scene", label: k, first: i === 0 });
    });
    cols.push({ id: "avg", label: DATA.version === "v1" ? "Avg." : "SR", group: null, first: true, digits: 1 });
    cols.push({ id: "spl", label: "SPL", group: null, digits: 3 });
    cols.push({ id: "ne_m", label: "NE (m)", group: null, digits: 2, lower: true });
    return cols.filter(function (c) { return showScene || c.block !== "scene"; });
  }

  function value(row, col) {
    if (col.id === "method") return row.method;
    if (!col.block) return row[col.id] === undefined ? null : row[col.id];
    return row[col.block][col.key];
  }

  // Best and second best per numeric column, so the table carries the same
  // emphasis the paper table does. Computed over every row, not the visible
  // ones, because hiding a block must not change what "best" means. A row
  // without the metric takes no part; NE is better when lower.
  function marksFor(col) {
    var vals = DATA.rows.map(function (r) { return value(r, col); })
      .filter(function (v) { return v !== null; });
    var sorted = vals.slice().sort(function (a, b) { return col.lower ? a - b : b - a; });
    return { best: sorted[0], second: sorted.find(function (v) { return v !== sorted[0]; }) };
  }

  function sortable(th, id, numeric) {
    th.className = (th.className ? th.className + " " : "") + "sortable";
    if (sortKey === id) th.appendChild(el("span", "arrow", sortDesc ? " ▾" : " ▴"));
    th.addEventListener("click", function () {
      if (sortKey === id) sortDesc = !sortDesc;
      else { sortKey = id; sortDesc = numeric; }
      render();
    });
  }

  function buildHead(cols) {
    var head = document.getElementById("lb-head");
    head.textContent = "";
    var top = el("tr"), leaf = el("tr");

    var rank = el("th", "rank", "#"); rank.rowSpan = 2; top.appendChild(rank);
    var method = el("th", null, "Method"); method.rowSpan = 2;
    sortable(method, "method", false); top.appendChild(method);

    [["instruction", "Instruction type", DATA.instruction_types],
     ["scene", "Scene class", DATA.scene_classes]].forEach(function (blk) {
      var members = cols.filter(function (c) { return c.block === blk[0]; });
      if (!members.length) return;
      var th = el("th", "group blockhead", blk[1]);
      th.colSpan = members.length;
      top.appendChild(th);
      members.forEach(function (c) {
        var lt = el("th", c.first ? "group" : null, c.label);
        sortable(lt, c.id, true);
        leaf.appendChild(lt);
      });
    });

    cols.filter(function (c) { return !c.block && c.id !== "method"; }).forEach(function (c) {
      var th = el("th", c.first ? "group" : null, c.label); th.rowSpan = 2;
      if (c.lower) th.title = "lower is better";
      sortable(th, c.id, !c.lower); top.appendChild(th);
    });

    head.appendChild(top);
    head.appendChild(leaf);
  }

  function buildBody(cols) {
    var body = document.getElementById("lb-body");
    body.textContent = "";

    var marks = {};
    cols.forEach(function (c) { if (c.id !== "method") marks[c.id] = marksFor(c); });

    var sortCol = cols.filter(function (c) { return c.id === sortKey; })[0] ||
                  cols[cols.length - 1];
    var rows = DATA.rows.slice().sort(function (a, b) {
      var x = value(a, sortCol), y = value(b, sortCol);
      if (x === null || y === null) return (x === null) - (y === null);
      var d = (typeof x === "string") ? x.localeCompare(y) : x - y;
      return sortDesc ? -d : d;
    });

    rows.forEach(function (r) {
      var tr = el("tr", r.method === DATA.reference ? "ours" : null);
      tr.appendChild(el("td", "rank", r.rank));
      cols.forEach(function (col) {
        if (col.id === "method") {
          var td = el("td");
          if (r.code) {
            var a = el("a", null, r.method);
            a.href = r.code;
            a.title = "code repository";
            td.appendChild(a);
          } else {
            td.appendChild(el("span", null, r.method));
          }
          var env = [r.torch && "torch " + r.torch, r.python && "Python " + r.python].filter(Boolean);
          if (env.length) td.appendChild(el("span", "links", "  · " + env.join(" · ")));
          var tag = el("span", "tag " + r.provenance,
            r.provenance === "evidence-pack" ? "verified" : "published");
          tag.title = r.provenance === "evidence-pack"
            ? "computed from an evidence pack that passed insight-bench verify"
            : "reported in " + (r.reference || "the paper") + ", not recomputed here";
          td.appendChild(tag);
          if (r.adapter === "coming-soon") {
            var soon = el("span", "tag soon", "code coming soon");
            soon.title = "this repository does not ship an adapter for it yet";
            td.appendChild(soon);
          } else if (r.adapter) {
            var ad = el("a", "tag adapter", "adapter");
            ad.href = REPO + r.adapter;
            ad.title = "the inference adapter in this repository: " + r.adapter;
            td.appendChild(ad);
          }
          if (r.weights) {
            var w = el("a", "tag weights", "weights");
            w.href = r.weights;
            w.title = "the model weights";
            td.appendChild(w);
          }
          tr.appendChild(td);
          return;
        }
        var v = value(r, col);
        var cls = col.first ? "group" : "";
        if (v === null) { tr.appendChild(el("td", (cls + " na").trim(), "—")); return; }
        var m = marks[col.id];
        if (v === m.best) cls += " best";
        else if (v === m.second) cls += " second";
        var digits = col.block ? (DATA.cell_digits === undefined ? 1 : DATA.cell_digits) : col.digits;
        tr.appendChild(el("td", cls.trim() || null, v.toFixed(digits)));
      });
      body.appendChild(tr);
    });
  }

  function buildToggle() {
    var host = document.getElementById("lb-controls");
    if (!host) return;
    host.textContent = "";
    var seg = el("span", "versions");
    VERSIONS.forEach(function (v) {
      var vb = el("button", "btn small" + (v === version ? " primary" : ""),
        v === "v2" ? "v2 (current)" : "v1 (archived)");
      vb.type = "button";
      vb.setAttribute("aria-pressed", v === version ? "true" : "false");
      vb.addEventListener("click", function () { if (v !== version) load(v); });
      seg.appendChild(vb);
    });
    host.appendChild(seg);
    var b = el("button", "btn small", showScene ? "Hide scene classes" : "Show scene classes");
    b.type = "button";
    b.addEventListener("click", function () { showScene = !showScene; render(); });
    host.appendChild(b);
    host.appendChild(el("span", "hint",
      showScene ? "  11 metric columns" : "  5 scene-class columns hidden"));
  }

  function render() {
    var cols = columns();
    buildHead(cols);
    buildBody(cols);
    buildToggle();
  }

  function boot(d) {
    DATA = d;
    document.getElementById("lb-caption").textContent =
      d.note + " " + d.rows.length + " policies, " + d.episodes.toLocaleString("en-US") +
      " episodes in " + d.scenes + " scenes, coordinate " + d.coordinate + ". Updated " + d.updated + ".";
    render();
  }

  function load(v) {
    var file = "data/leaderboard-" + v + ".json";
    var got = CACHE[v] ? Promise.resolve(CACHE[v]) : fetch(file).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
    got.then(function (d) {
      CACHE[v] = d;
      if (v !== version) { sortKey = "avg"; sortDesc = true; }
      version = v;
      if (history.replaceState) history.replaceState(null, "", v === "v1" ? "#v1" : location.pathname);
      boot(d);
    }).catch(function (e) {
      document.getElementById("lb-caption").textContent = "Could not load " + file + ": " + e.message;
    });
  }

  load(version);
  // Only a version hash switches the board: an in-page link such as
  // #leaderboard moves the view and must leave the version where it is.
  window.addEventListener("hashchange", function () {
    var h = location.hash;
    if (h !== "#v1" && h !== "#v2" && h !== "") return;
    var v = h === "#v1" ? "v1" : "v2";
    if (v !== version) load(v);
  });

  var copy = document.getElementById("copybib");
  if (copy) {
    copy.addEventListener("click", function () {
      navigator.clipboard.writeText(document.getElementById("bib").textContent).then(function () {
        copy.textContent = "Copied";
        setTimeout(function () { copy.textContent = "Copy BibTeX"; }, 1600);
      });
    });
  }
})();
