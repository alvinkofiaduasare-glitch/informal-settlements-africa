/*
 * Informal Settlements Atlas
 * District maps of deprived/unplanned fabric and core informal settlement, 2017 to 2026.
 *
 * Author: Alvin Kofi Adu-Asare
 * License: MIT
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ constants
  const C = { duf: "#D9962B", core: "#B22D1E", built: "#3F6FA8", ink: "#18232e", ink3: "#7a8692", grid: "#edf0f3", accent: "#0f7f74" };  // colours of the three map classes and the interface
  // 5-step colour ramps for the district choropleth (div = diverging, for change)
  const RAMPS = {
    amber: ["#fbeccb", "#f3c97c", "#d9962b", "#a8691a", "#6b3f0c"],
    red: ["#f9dcd6", "#ec9e8f", "#cf5a45", "#a3301f", "#661a10"],
    blue: ["#dde7f3", "#a9c1e0", "#6f96c8", "#3F6FA8", "#1f3d66"],
    div: ["#2c6e9e", "#9cc3df", "#ececec", "#f0b86a", "#b46a12"],
  };
  // District measures the user can choose. get(p, y) reads them from the district properties
  // (b = built, d = DUF, c = core km2 per year, from prepare_districts.py). The share is hidden under 0.3 km2 built.
  const MEASURES = {
    share: { label: "Share of built-up that is deprived", short: "Deprived share", unit: "%", ramp: "amber", dp: 0,
      get: (p, y) => (p[`b${y}`] >= 0.3 ? (100 * p[`d${y}`]) / p[`b${y}`] : null) },
    duf: { label: "Deprived/unplanned area", short: "Deprived area", unit: "km²", ramp: "amber", dp: 1, get: (p, y) => p[`d${y}`] },
    core: { label: "Core informal area", short: "Core informal", unit: "km²", ramp: "red", dp: 1, get: (p, y) => p[`c${y}`] },
    change: { label: "Change in deprived area since 2017", short: "Change since 2017", unit: "km²", ramp: "div", dp: 1, signed: true,
      get: (p, y) => p[`d${y}`] - p.d2017 },
    built: { label: "Built-up area", short: "Built-up", unit: "km²", ramp: "blue", dp: 1, get: (p, y) => p[`b${y}`] },
  };
  const ROLE = { development: ["Development site", "b-dev"], test: ["Checked", "b-test"], unlabelled: ["Not checked", "b-none"] };  // badge text and CSS class per city role
  const CAT = { nonbuilt: ["Non-built", "#ffffff"], formal: ["Other built-up", C.built], duf: ["Deprived/unplanned", C.duf], core: ["Core informal", C.core], noimg: ["No clear image", "#c9ced4"], disagree: ["Interpreters disagree", "#8a8a8a"] };  // label categories of the sample cells: name and colour

  // small helpers: select one / all elements, number formatting, signed numbers, HTML escaping
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const fmt = (v, d = 1) => (v == null || !isFinite(v) ? "n/a" : Number(v).toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const sgn = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + fmt(Math.abs(v), d);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ------------------------------------------------------------------ state
  // S = everything the user has chosen (city, year, measure, district, layers, basemap); saved in the URL
  const S = { city: null, year: 2026, measure: "share", district: null, detail: false, rl: { cls: true, core: true, prob: false }, rop: 0.85, cells: false, bm: "imagery", showAll: false, q: "" };
  let META, YEARS = [2017, 2020, 2023, 2026], CITY = null, STATS = null, DIST = null;
  const cache = {};
  // fetch JSON once and keep it in memory
  const get = (url) => (cache[url] = cache[url] || fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.json(); }));

  // ------------------------------------------------------------------ map
  // Leaflet map, with panes that fix the drawing order of outline, 100 m detail, districts and markers
  const map = L.map("map", { zoomControl: false, minZoom: 3, maxZoom: 17, zoomSnap: 0.25 });
  L.control.zoom({ position: "bottomright" }).addTo(map);
  L.control.scale({ imperial: false, position: "bottomleft" }).addTo(map);
  map.attributionControl.setPrefix(false);
  map.createPane("outline").style.zIndex = 250;
  map.createPane("detail").style.zIndex = 380;
  map.createPane("districts").style.zIndex = 400;
  map.createPane("top").style.zIndex = 450;

  const OSM = "&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a> contributors";
  // basemaps that need no API key: Esri World Imagery, OpenStreetMap, or none
  const BASE = {
    imagery: () => L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics" }),
    streets: () => L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: OSM }),
    none: () => null,
  };
  let base = null, outline = null, tilesOk = false, tileErrs = 0;
  // Switch the basemap; if its tiles fail to load, the Africa country outline is shown instead.
  function setBase(k) {
    S.bm = k;
    if (base) map.removeLayer(base);
    base = BASE[k]();
    tilesOk = false; tileErrs = 0;
    if (base) {
      base.on("tileload", () => { tilesOk = true; syncOutline(); });
      base.on("tileerror", () => { if (++tileErrs > 4 && !tilesOk) syncOutline(true); });
      base.addTo(map);
    }
    $$(".bm button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.bm === k));
    syncOutline();
    saveHash();
  }
  // country outline only when there is no basemap (chosen or failed)
  function syncOutline(offline) {
    if (!outline) return;
    (S.bm === "none" || offline) ? outline.addTo(map) : map.removeLayer(outline);
  }
  get("data/africa_countries.geojson").then((gj) => {
    outline = L.geoJSON(gj, { pane: "outline", interactive: false, style: { color: "#a5b1bc", weight: 0.8, fillColor: "#ffffff", fillOpacity: 0.7 } });
    syncOutline();
  }).catch(() => {});

  // ------------------------------------------------------------------ colour scale
  let breaks = [];
  // Class breaks for the colour scale: quintiles of all districts and years, or symmetric breaks for change.
  function computeBreaks() {
    const m = MEASURES[S.measure];
    const vals = [];
    DIST.features.forEach((f) => YEARS.forEach((y) => { const v = m.get(f.properties, y); if (v != null && isFinite(v)) vals.push(v); }));
    if (m.signed) {
      const a = Math.max(0.5, ...vals.map(Math.abs));
      const t = niceRound(a);
      breaks = [-t * 0.5, -t * 0.1, t * 0.1, t * 0.5];
    } else {
      vals.sort((a, b) => a - b);
      const q = (p) => vals[Math.min(vals.length - 1, Math.floor(p * vals.length))];
      breaks = [q(0.2), q(0.4), q(0.6), q(0.8)].map(niceRound);
      for (let i = 1; i < breaks.length; i++) if (breaks[i] <= breaks[i - 1]) breaks[i] = breaks[i - 1] + (m.unit === "%" ? 1 : 0.1);
    }
  }
  // round breaks to readable numbers
  function niceRound(v) {
    if (Math.abs(v) >= 20) return Math.round(v);
    if (Math.abs(v) >= 2) return Math.round(v * 2) / 2;
    return Math.round(v * 10) / 10;
  }
  // colour of a value (grey when there is no value)
  function colourFor(v) {
    if (v == null || !isFinite(v)) return "#e6e9ec";
    const r = RAMPS[MEASURES[S.measure].ramp];
    let i = 0; while (i < breaks.length && v >= breaks[i]) i++;
    return r[i];
  }
  // draw the colour legend for the current measure
  function drawScale() {
    const m = MEASURES[S.measure];
    $("#lc-current").textContent = m.short;
    const r = RAMPS[m.ramp];
    const lab = (v) => (m.signed ? sgn(v, m.dp) : fmt(v, m.dp));
    $("#scale").innerHTML = `<div class="ramp">${r.map((c) => `<i style="background:${c}"></i>`).join("")}</div>
      <div class="ticks"><span></span>${breaks.map((b) => `<span>${lab(b)}</span>`).join("")}<span></span></div>
      <div class="unit">${esc(m.label)} (${m.unit}), ${S.year}${m.signed && S.year === 2017 ? ". Pick a later year to see change." : ""}</div>`;
  }

  // ------------------------------------------------------------------ districts layer
  let distLayer = null, selLayer = null, hoverLayer = null;
  const tip = $("#hover-tip");
  // Style of one district: filled by the measure, or outline only when the 100 m detail is shown.
  function styleFor(f) {
    const sel = S.district === f.properties.id;
    if (S.detail) return { pane: "districts", color: sel ? "#ffffff" : "#ffffff", weight: sel ? 3 : 1, fillOpacity: 0, opacity: sel ? 1 : 0.7, dashArray: sel ? null : "3 3" };
    return { pane: "districts", color: sel ? C.ink : "#ffffff", weight: sel ? 3 : 1.2, fillColor: colourFor(MEASURES[S.measure].get(f.properties, S.year)), fillOpacity: 0.78, opacity: 1 };
  }
  // Draw the districts with hover (tooltip, highlight in the list) and click (open the district profile).
  function drawDistricts() {
    if (distLayer) map.removeLayer(distLayer);
    distLayer = L.geoJSON(DIST, {
      style: styleFor, interactive: !S.detail,
      onEachFeature: (f, l) => {
        l.on("mouseover", (e) => { hoverLayer = l; l.setStyle({ weight: 3, color: C.ink }); l.bringToFront(); showTip(f, e); highlightRow(f.properties.id, true); });
        l.on("mousemove", (e) => moveTip(e));
        l.on("mouseout", () => { hoverLayer = null; l.setStyle(styleFor(f)); tip.hidden = true; highlightRow(f.properties.id, false); });
        l.on("click", () => selectDistrict(f.properties.id, true));
      },
    }).addTo(map);
  }
  function restyle() { if (distLayer) distLayer.setStyle(styleFor); }
  // hover tooltip with the district name and value
  function showTip(f, e) {
    const m = MEASURES[S.measure];
    const v = m.get(f.properties, S.year);
    tip.innerHTML = `<b>${esc(f.properties.name)}</b><span class="v">${v == null ? "too little built-up" : (m.signed ? sgn(v, m.dp) : fmt(v, m.dp)) + " " + m.unit}</span><br><span style="opacity:.75">${esc(m.short)}, ${S.year}. Click for details</span>`;
    tip.hidden = false; moveTip(e);
  }
  function moveTip(e) {
    const p = e.containerPoint, W = map.getSize().x;
    tip.style.left = `${Math.min(p.x + 16, W - 270)}px`; tip.style.top = `${p.y + 16}px`;
  }

  // ------------------------------------------------------------------ 100 m detail and sample cells
  const detail = { cls: null, core: null, prob: null };
  const RFILE = { cls: "classes", core: "core", prob: "prob" };
  // Show the 100 m overlay images (classes, core, probability) for the chosen year.
  function syncDetail() {
    ["cls", "core", "prob"].forEach((k) => { if (detail[k]) { map.removeLayer(detail[k]); detail[k] = null; } });
    $("#dist-opts").hidden = S.detail; $("#pix-opts").hidden = !S.detail;
    $$(".view button").forEach((b) => b.setAttribute("aria-checked", (b.dataset.view === "pixels") === S.detail));
    if (S.detail && CITY) {
      ["prob", "cls", "core"].forEach((k) => {
        if (S.rl[k]) detail[k] = L.imageOverlay(`data/${CITY.id}/${RFILE[k]}_${S.year}.png`, CITY.bounds, { pane: "detail", className: "pix", opacity: S.rop }).addTo(map);
      });
    }
  }
  // switch between district view and 100 m detail view
  function setView(pixels) {
    S.detail = pixels; tip.hidden = true;
    syncDetail();
    if (DIST) drawDistricts();
    saveHash();
  }
  // pixel query from the encoded grids (R: class + 3 x core flag, G: p(deprived), B: p(core))
  const qcache = {};
  // Load the query_<year>.png images into canvases once, so clicked cells can be read without a server.
  function loadQuery(city) {
    return (qcache[city] = qcache[city] || Promise.all(YEARS.map((y) => new Promise((res) => {
      const im = new Image();
      im.onload = () => { const c = document.createElement("canvas"); c.width = im.width; c.height = im.height; const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); res({ w: im.width, h: im.height, d: x.getImageData(0, 0, im.width, im.height).data }); };
      im.onerror = () => res(null);
      im.src = `data/${city}/query_${y}.png`;
    }))));
  }
  // Value of the 100 m cell under a map position: class, P(DUF) and P(core), stored as 0-250 in G and B.
  function pixelAt(ll, q) {
    if (!q) return null;
    const nw = L.CRS.EPSG3857.project(L.latLng(CITY.bounds[1][0], CITY.bounds[0][1]));
    const se = L.CRS.EPSG3857.project(L.latLng(CITY.bounds[0][0], CITY.bounds[1][1]));
    const p = L.CRS.EPSG3857.project(ll);
    const x = Math.floor(((p.x - nw.x) / (se.x - nw.x)) * q.w), y = Math.floor(((p.y - nw.y) / (se.y - nw.y)) * q.h);
    if (x < 0 || y < 0 || x >= q.w || y >= q.h) return null;
    const i = (y * q.w + x) * 4, r = q.d[i];
    if (r === 255) return null;
    return { k: r >= 3 ? "core" : ["nonbuilt", "formal", "duf"][r % 3], pd: q.d[i + 1] / 250, pc: q.d[i + 2] / 250 };
  }
  // Click in detail view: popup with the class and probabilities of that cell in every year.
  map.on("click", async (e) => {
    if (!S.detail || !CITY) return;
    const qs = await loadQuery(CITY.id);
    let dname = "";
    DIST.features.forEach((f) => { if (!dname && L.geoJSON(f).getBounds().contains(e.latlng) && inside(e.latlng, f.geometry)) dname = f.properties.name; });
    const rows = YEARS.map((y, i) => {
      const px = pixelAt(e.latlng, qs[i]);
      return `<tr${y === S.year ? ' style="font-weight:700"' : ""}><td>${y}</td><td>${px ? `<i style="background:${CAT[px.k][1]};border:1px solid #ccc"></i>${CAT[px.k][0]}` : "outside map"}</td><td>${px ? fmt(px.pd, 2) : ""}</td></tr>`;
    }).join("");
    L.popup({ maxWidth: 320 }).setLatLng(e.latlng).setContent(`<div class="pop"><b>100 m cell</b>${dname ? ` in ${esc(dname)}` : ""}<table><tr style="color:#7a8692"><td>Year</td><td>Map class</td><td>p(deprived)</td></tr>${rows}</table></div>`).openOn(map);
  });
  // point-in-polygon test (ray casting) for district names in the popup
  function inside(ll, g) {
    const polys = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
    const x = ll.lng, y = ll.lat;
    return polys.some((rings) => {
      let ins = false;
      rings.forEach((ring) => { for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) { const [xi, yi] = ring[i], [xj, yj] = ring[j]; if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) ins = !ins; } });
      return ins;
    });
  }
  let cellLayer = null;
  // Interpreter label -> category: code 9 no image, 3 core, 2 with DUF "Y" deprived, other 2 built, 1 non-built.
  function labelCat(c, d) {
    if (c == null) return null;
    if (c === 9) return "noimg";
    if (c === 3) return "core";
    if (c === 2) return d === "Y" ? "duf" : "formal";
    return "nonbuilt";
  }
  // category shown for a cell: the shared label, or "disagree"
  function cellCat(p, y) {
    const a = labelCat(p[`KO_c${y}`], p[`KO_d${y}`]), b = labelCat(p[`YB_c${y}`], p[`YB_d${y}`]);
    if (!a || !b) return a || b;
    return a === b ? a : "disagree";
  }
  // Show the labelled sample cells as dots, with both interpreters' labels in the popup.
  async function syncCells() {
    if (cellLayer) { map.removeLayer(cellLayer); cellLayer = null; }
    if (!S.cells || !CITY || !CITY.n_cells) return;
    const gj = await get(`data/${CITY.id}/validation_cells.geojson`);
    if (!S.cells) return;
    cellLayer = L.layerGroup(gj.features.map((f) => {
      const k = cellCat(f.properties, S.year) || "noimg";
      const c = L.geoJSON(f).getBounds().getCenter();
      const m = L.circleMarker(c, { pane: "top", radius: 5, color: k === "disagree" ? "#555" : C.ink, weight: 1.2, dashArray: k === "disagree" ? "2 2" : null, fillColor: CAT[k][1], fillOpacity: 0.95 });
      const rows = YEARS.map((y) => {
        const a = labelCat(f.properties[`KO_c${y}`], f.properties[`KO_d${y}`]), b = labelCat(f.properties[`YB_c${y}`], f.properties[`YB_d${y}`]);
        return `<tr${y === S.year ? ' style="font-weight:700"' : ""}><td>${y}</td><td>${a ? CAT[a][0] : "n/a"}</td><td>${b ? CAT[b][0] : "n/a"}</td></tr>`;
      }).join("");
      m.bindPopup(`<b>Sample cell ${esc(f.properties.id)}</b><table style="margin-top:6px;border-collapse:collapse"><tr style="color:#7a8692"><td>Year</td><td>Interpreter 1</td><td>Interpreter 2</td></tr>${rows}</table>`);
      return m;
    })).addTo(map);
  }

  // ------------------------------------------------------------------ side panel
  let chart = null;
  // Reliability note for the city: F1 of the DUF map against the labels, shown as 1 to 4 dots.
  function reliability() {
    const a = STATS.accuracy;
    let f1 = null;
    if (a && a.kind === "transfer") f1 = a.duf["LOCO+LOC"];
    if (a && a.kind === "accra") { const r = a.rows.find((x) => x.map === "Broad ensemble (map)"); f1 = YEARS.reduce((s, y) => s + r[y], 0) / YEARS.length; }
    if (f1 == null) return `<div class="reliab"><div><b>Not checked against labels.</b> Treat these maps as a first look.</div></div>`;
    const n = f1 >= 0.75 ? 4 : f1 >= 0.65 ? 3 : f1 >= 0.5 ? 2 : 1;
    const word = ["", "weak", "fair", "good", "very good"][n];
    return `<div class="reliab"><div><b>Deprived fabric map: ${word}</b> (F1 ${fmt(f1, 2)} against interpreter labels).<br><span class="dots">${[1, 2, 3, 4].map((i) => `<i class="${i <= n ? "on" : ""}"></i>`).join("")}</span><br>Core informal map: ${CITY.id === "accra" ? "fair (F1 about 0.6)" : "indicative only, it overmaps outside Accra"}.</div></div>`;
  }
  // city map areas in km2 for one year
  function cityTotals(y) {
    const A = STATS.map_area_km2[y];
    return { b: A.built, d: A.duf, c: A.core };
  }
  // the three headline numbers with change since 2017
  function bigNumbers(t, t0) {
    const cell = (k, col, v, v0) => `<div><div class="k"><i style="background:${col}"></i>${k}</div><div class="v">${fmt(v, v >= 100 ? 0 : 1)}<small>km²</small></div><div class="d">${S.year === 2017 ? "&nbsp;" : `${sgn(v - v0, v >= 100 ? 0 : 1)} since 2017`}</div></div>`;
    return `<div class="big">${cell("Built-up", C.built, t.b, t0.b)}${cell("Deprived", C.duf, t.d, t0.d)}${cell("Core", C.core, t.c, t0.c)}</div>`;
  }
  // districts sorted by the current measure, for the ranked list
  function ranked() {
    const m = MEASURES[S.measure];
    return DIST.features.map((f) => ({ id: f.properties.id, name: f.properties.name, v: m.get(f.properties, S.year) }))
      .filter((r) => r.v != null).sort((a, b) => b.v - a.v);
  }
  // Side panel for the whole city: totals, reliability, sample estimates and the ranked district list.
  function renderCity() {
    const t = cityTotals(S.year), t0 = cityTotals(2017);
    const share = t.b ? (100 * t.d) / t.b : 0;
    const shareR = DIST.features.map((f) => ({ n: f.properties.name, v: MEASURES.share.get(f.properties, S.year), b: f.properties[`b${S.year}`] })).filter((r) => r.v != null && r.b >= 2).sort((a, b) => b.v - a.v);
    const top = shareR[0];
    const m = MEASURES[S.measure];
    let rows = ranked();
    if (S.q) rows = rows.filter((r) => r.name.toLowerCase().includes(S.q.toLowerCase()));
    const max = Math.max(...rows.map((r) => Math.abs(r.v)), 0.001);
    const shown = S.showAll || S.q ? rows : rows.slice(0, 10);
    const [role, cls] = ROLE[CITY.role];
    $("#side-body").innerHTML = `
      <div class="crumb"><button data-go="home">All cities</button> <span>›</span> <span>${esc(CITY.name)}</span></div>
      <h2>${esc(CITY.name)} <span class="badge ${cls}">${role}</span></h2>
      <div class="sub">${esc(CITY.country)} · ${CITY.n_units} ${esc(CITY.unit_name.toLowerCase())} · ${S.year}</div>
      ${bigNumbers(t, t0)}
      <div class="sentence">In ${S.year}, about <b>${fmt(share, 0)}%</b> of built-up land in ${esc(CITY.name)} was deprived/unplanned fabric.${top ? ` The highest share was in <b>${esc(top.n)}</b> (${fmt(top.v, 0)}%).` : ""}</div>
      <div class="sec"><span>${esc(m.short)} by ${esc(CITY.unit_name.toLowerCase())}</span><span class="pill">${S.year}</span></div>
      <input class="search" id="search" type="search" placeholder="Find a ${esc(singular(CITY.unit_name))}" value="${esc(S.q)}" aria-label="Find a district">
      <ul class="rank" id="rank">${shown.map((r, i) => `<li data-id="${r.id}" tabindex="0"><span class="n">${rows.indexOf(r) + 1}</span><span class="nm" title="${esc(r.name)}">${esc(shortName(r.name))}</span><span class="bar"><i style="width:${(100 * Math.abs(r.v)) / max}%;background:${m.signed ? (r.v < 0 ? RAMPS.div[1] : RAMPS.div[3]) : RAMPS[m.ramp][2]}"></i></span><span class="val">${m.signed ? sgn(r.v, m.dp) : fmt(r.v, m.dp)}${m.unit === "%" ? "%" : ""}</span></li>`).join("")}</ul>
      ${rows.length > 10 && !S.q ? `<button class="more" id="more">${S.showAll ? "Show top 10" : `Show all ${rows.length}`}</button>` : ""}
      <div class="sec"><span>Trend in mapped area</span></div>
      <div class="chart"><canvas id="chart" aria-label="Line chart of mapped area by year"></canvas></div>
      ${reliability()}
      ${sampleBlock()}
      <p class="note">${esc(CITY.note)}</p>`;
    drawChart(YEARS.map((y) => STATS.map_area_km2[y].duf), YEARS.map((y) => STATS.map_area_km2[y].core));
    wireSide();
  }
  function singular(s) { const w = s.toLowerCase(); return w.endsWith("ies") ? w.slice(0, -3) + "y" : w.endsWith("s") ? w.slice(0, -1) : w; }
  // sample-based area estimates with 95% intervals (more reliable than map areas)
  function sampleBlock() {
    const s = STATS.sample_area_km2;
    if (!s) return "";
    if (CITY.id === "accra") {
      return `<div class="sec"><span>City-wide estimate from labelled sample</span></div><div class="est"><table>
        <tr><th>km²</th>${YEARS.map((y) => `<th>${y}</th>`).join("")}</tr>
        <tr><td>Deprived</td>${YEARS.map((y) => `<td>${fmt(s.duf[y][0], 0)}<br><span class="ci">±${fmt(s.duf[y][1], 0)}</span></td>`).join("")}</tr>
        <tr><td>Core</td>${YEARS.map((y) => `<td>${fmt(s.core[y][0], 0)}<br><span class="ci">±${fmt(s.core[y][1], 0)}</span></td>`).join("")}</tr></table>
        <p class="note">The most reliable figures for reporting. ± is the 95% interval. Change 2017 to 2026 is within the uncertainty.</p></div>`;
    }
    const r = (k, n) => s[k] ? `<tr><td>${n}</td><td>${fmt(s[k]["2017"][0])} <span class="ci">±${fmt(s[k]["2017"][1])}</span></td><td>${fmt(s[k]["2026"][0])} <span class="ci">±${fmt(s[k]["2026"][1])}</span></td><td>${sgn(s[k].change[0])}</td></tr>` : "";
    return `<div class="sec"><span>City-wide estimate from labelled sample</span></div><div class="est"><table>
      <tr><th>km²</th><th>2017</th><th>2026</th><th>Change</th></tr>${r("duf", "Deprived")}${r("core", "Core")}</table>
      <p class="note">The most reliable figures for reporting. ± is the 95% interval.</p></div>`;
  }
  // Side panel for one district: its numbers and a chart over the four years.
  function renderDistrict(f) {
    const p = f.properties;
    const t = { b: p[`b${S.year}`], d: p[`d${S.year}`], c: p[`c${S.year}`] }, t0 = { b: p.b2017, d: p.d2017, c: p.c2017 };
    const share = t.b >= 0.3 ? (100 * t.d) / t.b : null;
    const ct = cityTotals(S.year), cshare = (100 * ct.d) / ct.b;
    const rs = DIST.features.map((g) => ({ id: g.properties.id, v: MEASURES.share.get(g.properties, S.year) })).filter((r) => r.v != null).sort((a, b) => b.v - a.v);
    const rank = rs.findIndex((r) => r.id === p.id) + 1;
    let cmp = "";
    if (share != null) {
      const ratio = share / cshare;
      cmp = ratio > 1.15 ? `higher than the city average of ${fmt(cshare, 0)}%` : ratio < 0.85 ? `lower than the city average of ${fmt(cshare, 0)}%` : `close to the city average of ${fmt(cshare, 0)}%`;
    }
    $("#side-body").innerHTML = `
      <div class="crumb"><button data-go="home">All cities</button> <span>›</span> <button data-go="city">${esc(CITY.name)}</button> <span>›</span></div>
      <h2>${esc(p.name)}</h2>
      <div class="sub">${esc(singular(CITY.unit_name))[0].toUpperCase() + esc(singular(CITY.unit_name)).slice(1)} · ${fmt(p.area_km2, 0)} km² in the study area · ${S.year}</div>
      ${bigNumbers(t, t0)}
      <div class="sentence">${share == null ? "Too little built-up land here for a reliable share." : `In ${S.year}, <b>${fmt(share, 0)}%</b> of built-up land here was deprived/unplanned fabric, ${cmp}. It ranks <b>${rank} of ${rs.length}</b> ${esc(CITY.unit_name.toLowerCase())} on this measure.`}</div>
      <div class="sec"><span>Trend in mapped area</span></div>
      <div class="chart"><canvas id="chart" aria-label="Line chart of mapped area by year"></canvas></div>
      <div class="sec"><span>Share of built-up that is deprived</span></div>
      <div class="est"><table><tr><th></th>${YEARS.map((y) => `<th>${y}</th>`).join("")}</tr>
        <tr><td>${esc(shortName(p.name))}</td>${YEARS.map((y) => `<td>${fmt(MEASURES.share.get(p, y), 0)}%</td>`).join("")}</tr>
        <tr><td>${esc(CITY.name)}</td>${YEARS.map((y) => `<td>${fmt((100 * STATS.map_area_km2[y].duf) / STATS.map_area_km2[y].built, 0)}%</td>`).join("")}</tr></table></div>
      <p class="note">District figures add up 100 m map cells. Year-to-year differences include model noise, so treat small changes with care.</p>
      <button class="more" data-go="city">Back to ${esc(CITY.name)}</button>`;
    drawChart(YEARS.map((y) => p[`d${y}`]), YEARS.map((y) => p[`c${y}`]));
    wireSide();
  }
  function shortName(n) { return n.replace(/ (Metropolitan|Municipal) District$/, "").replace(/ District$/, "").replace(/ Municipal$/, "").replace(/ MC$/, ""); }
  // line chart of built, DUF and core area per year for a district
  function drawChart(d, c) {
    if (chart) chart.destroy();
    const el = $("#chart");
    if (!el) return;
    chart = new Chart(el, {
      type: "line",
      data: { labels: YEARS.map(String), datasets: [
        { label: "Deprived/unplanned", data: d, borderColor: C.duf, backgroundColor: C.duf, borderWidth: 2.5, pointRadius: (x) => (YEARS[x.dataIndex] === S.year ? 6 : 3.5), tension: 0 },
        { label: "Core informal", data: c, borderColor: C.core, backgroundColor: C.core, borderWidth: 2.5, pointRadius: (x) => (YEARS[x.dataIndex] === S.year ? 6 : 3.5), tension: 0 },
      ] },
      options: {
        responsive: true, maintainAspectRatio: false, animation: { duration: 300 },
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 8, boxHeight: 8, color: C.ink, padding: 12 } },
          tooltip: { backgroundColor: C.ink, padding: 9, callbacks: { label: (x) => ` ${x.dataset.label}: ${fmt(x.parsed.y)} km²` } } },
        scales: { x: { grid: { display: false }, ticks: { color: C.ink3 } },
          y: { beginAtZero: true, grid: { color: C.grid }, border: { display: false }, ticks: { color: C.ink3, maxTicksLimit: 5 }, title: { display: true, text: "km²", color: C.ink3 } } },
      },
    });
  }
  // connect buttons, list rows and search box in the side panel
  function wireSide() {
    $$("[data-go]").forEach((b) => b.addEventListener("click", () => (b.dataset.go === "home" ? goHome() : selectDistrict(null, true))));
    $$("#rank li").forEach((li) => {
      const go = () => selectDistrict(li.dataset.id, true);
      li.addEventListener("click", go);
      li.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
      li.addEventListener("mouseenter", () => flash(li.dataset.id, true));
      li.addEventListener("mouseleave", () => flash(li.dataset.id, false));
    });
    const more = $("#more"); if (more) more.addEventListener("click", () => { S.showAll = !S.showAll; renderSide(); });
    const s = $("#search");
    if (s) s.addEventListener("input", () => { S.q = s.value; const pos = s.selectionStart; renderSide(); const n = $("#search"); n.focus(); n.setSelectionRange(pos, pos); });
  }
  // highlight a district on the map while its list row is hovered
  function flash(id, on) {
    if (!distLayer) return;
    distLayer.eachLayer((l) => { if (l.feature.properties.id === id) { on ? (l.setStyle({ weight: 3, color: C.ink }), l.bringToFront()) : l.setStyle(styleFor(l.feature)); } });
  }
  function highlightRow(id, on) { const li = $(`#rank li[data-id="${id}"]`); if (li) li.classList.toggle("hl", on); }
  // redraw the side panel for the city or the selected district
  function renderSide() {
    if (!CITY) return;
    const f = S.district && DIST.features.find((x) => x.properties.id === S.district);
    f ? renderDistrict(f) : renderCity();
  }

  // ------------------------------------------------------------------ navigation
  // Open a city: load its districts and statistics, fit the map and draw everything.
  async function openCity(id, opts = {}) {
    stopPlay();
    CITY = META.cities.find((c) => c.id === id);
    if (!CITY) return goHome();
    S.city = id; S.q = ""; S.showAll = false;
    if (!opts.keepDistrict) S.district = null;
    document.body.classList.remove("home");
    map.invalidateSize();
    $("#city-select").value = id;
    $("#cells-row").hidden = !CITY.n_cells;
    if (homeLayer) map.removeLayer(homeLayer);
    [STATS, DIST] = await Promise.all([get(`data/${id}/stats.json`), get(`data/${id}/districts.geojson`)]);
    computeBreaks(); drawScale(); drawDistricts(); syncDetail(); syncCells();
    const f = S.district && DIST.features.find((x) => x.properties.id === S.district);
    if (f) map.fitBounds(L.geoJSON(f).getBounds(), { ...fitOpts(), maxZoom: 14 });
    else map.fitBounds(distLayer.getBounds(), fitOpts());
    renderSide(); saveHash();
    // warm the cache for smooth playback
    YEARS.forEach((y) => { new Image().src = `data/${id}/classes_${y}.png`; new Image().src = `data/${id}/core_${y}.png`; });
    loadQuery(id);
  }
  // map padding so features are not hidden under the side panels (smaller on phones)
  function padding() {
    const w = window.innerWidth;
    return w < 820 ? [20, 20] : { paddingTopLeft: [300, 30], paddingBottomRight: [410, 30] };
  }
  // select a district (or none) and zoom to it
  function selectDistrict(id, fly) {
    S.district = id;
    restyle();
    if (fly) {
      const opt = fitOpts();
      if (id) { const f = DIST.features.find((x) => x.properties.id === id); map.flyToBounds(L.geoJSON(f).getBounds(), { ...opt, maxZoom: 14, duration: 0.8 }); }
      else map.flyToBounds(distLayer.getBounds(), { ...opt, duration: 0.8 });
    }
    renderSide(); saveHash();
  }
  function fitOpts() { const p = padding(); return Array.isArray(p) ? { padding: p } : p; }

  let homeLayer = null;
  // back to the home page with all cities
  function goHome() {
    stopPlay();
    S.city = null; S.district = null; CITY = null;
    document.body.classList.add("home");
    [distLayer, cellLayer, detail.cls, detail.core, detail.prob].forEach((l) => l && map.removeLayer(l));
    distLayer = cellLayer = detail.cls = detail.core = detail.prob = null;
    if (homeLayer) homeLayer.addTo(map);
    const w = window.innerWidth;
    map.invalidateSize();
    const bb = L.latLngBounds(META.cities.map((c) => c.center)).pad(0.12);
    const o = w < 820 ? { paddingTopLeft: [10, 10], paddingBottomRight: [10, Math.round(window.innerHeight * 0.45)] } : { paddingTopLeft: [470, 20] };
    map._loaded ? map.flyToBounds(bb, { ...o, duration: 0.8 }) : map.fitBounds(bb, o);
    saveHash();
  }
  // home page: one button per city, grouped by role
  async function buildHome() {
    const groups = [["development", "Development site"], ["test", "Checked against labels"], ["unlabelled", "Mapped, not yet checked"]];
    const stats = await Promise.all(META.cities.map((c) => get(`data/${c.id}/stats.json`)));
    const st = Object.fromEntries(META.cities.map((c, i) => [c.id, stats[i]]));
    $("#city-grid").innerHTML = groups.map(([role, title]) => `<div class="grp">${title}</div>` + META.cities.filter((c) => c.role === role).map((c) => {
      const a = st[c.id].map_area_km2["2026"];
      return `<button class="city-btn" data-city="${c.id}"><b>${esc(c.name)}</b><span class="cc">${esc(c.country)} · ${c.n_units} ${esc(c.unit_name.toLowerCase())}</span><span class="num"><strong>${fmt((100 * a.duf) / a.built, 0)}%</strong><small>deprived, 2026</small></span></button>`;
    }).join("")).join("");
    $$(".city-btn").forEach((b) => b.addEventListener("click", () => openCity(b.dataset.city)));
    const col = { development: C.accent, test: "#2c5281", unlabelled: "#b07214" };
    homeLayer = L.layerGroup(META.cities.map((c) => {
      const a = st[c.id].map_area_km2["2026"];
      const m = L.circleMarker(c.center, { pane: "top", radius: 6 + Math.sqrt(a.duf) * 0.9, color: "#fff", weight: 2, fillColor: col[c.role], fillOpacity: 0.9 });
      m.bindTooltip(c.name, { permanent: true, direction: "right", className: "city-label", offset: [8, 0] });
      m.on("click", () => openCity(c.id));
      return m;
    }));
    if (!S.city) homeLayer.addTo(map);
  }

  // ------------------------------------------------------------------ year and playback
  // change the year shown everywhere
  function setYear(y, quiet) {
    S.year = y;
    $$("#years button").forEach((b) => b.setAttribute("aria-checked", +b.dataset.y === y));
    if (!CITY) return;
    drawScale(); restyle(); syncDetail(); syncCells();
    if (hoverLayer) showTip(hoverLayer.feature, { containerPoint: L.point(parseFloat(tip.style.left) - 16, parseFloat(tip.style.top) - 16) });
    renderSide();
    if (!quiet) saveHash();
  }
  let playT = null;
  // Play: step through the years automatically
  function startPlay() {
    if (!CITY) return;
    $("#play").classList.add("on"); $(".lbl", $("#play")).textContent = "Pause";
    let i = 0;
    setYear(YEARS[0], true);
    playT = setInterval(() => { i = (i + 1) % YEARS.length; setYear(YEARS[i], true); if (i === YEARS.length - 1) { stopPlay(); saveHash(); } }, 1500);
  }
  function stopPlay() { clearInterval(playT); playT = null; const p = $("#play"); p.classList.remove("on"); $(".lbl", p).textContent = "Play"; }

  // ------------------------------------------------------------------ url state
  // store the current view in the address (#city=..&y=..&m=..) so it can be shared or bookmarked
  function saveHash() {
    const h = new URLSearchParams();
    if (S.city) { h.set("city", S.city); h.set("y", S.year); h.set("m", S.measure); }
    if (S.district) h.set("d", S.district);
    if (S.detail) h.set("view", "raster");
    if (S.bm !== "imagery") h.set("bg", S.bm);
    history.replaceState(null, "", h.toString() ? "#" + h : location.pathname);
  }
  // read a view back from the address
  function readHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (YEARS.includes(+h.get("y"))) S.year = +h.get("y");
    if (MEASURES[h.get("m")]) S.measure = h.get("m");
    if (BASE[h.get("bg")]) S.bm = h.get("bg");
    S.detail = h.get("view") === "raster";
    S.district = h.get("d");
    return h.get("city");
  }

  // ------------------------------------------------------------------ downloads
  // Download dialog. Locally (serve.py) the files are served from /download/; online (GitHub Pages)
  // the links point to the zips attached to the GitHub release data-v1.0.
  async function drawDownloads() {
    const el = $("#dl-list"), c = $("#dl-city").value;
    let D = null;
    try { D = await get("data/downloads.json"); } catch (e) { /* not available */ }
    if (!D) { el.innerHTML = `<p class="note">The file list is not available.</p>`; return; }
    const size = (b) => (b > 1e6 ? `${fmt(b / 1e6, 1)} MB` : `${fmt(b / 1e3, 0)} kB`);
    // Online copies (GitHub Pages) have no /download/ folder: offer the zips of the GitHub release instead.
    const relBase = releaseBase(D);
    let local = false;
    if (!relBase || location.protocol !== "https:" || !location.hostname.endsWith(".github.io")) {
      local = await fetch(`${D.base}README.md`, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
    }
    if (!local && relBase) {
      const z = D.release.cities[c];
      el.innerHTML = (z ? `<h4>This city, all files</h4><a href="${relBase}${z.name}"><span>${esc(z.name)}</span><span>${size(z.bytes)}</span></a>` : "") +
        `<h4>All cities</h4>` + D.release.shared.map((f) => `<a href="${relBase}${f.name}"><span>${esc(f.name)}</span><span>${size(f.bytes)}</span></a>`).join("") +
        `<p class="note">Each city zip holds its maps (GeoTIFF), vectors (GeoPackage and shapefiles), checked sample labels and processed satellite imagery. To pick single files, run the atlas on your own computer with <code>python3 serve.py</code>.</p>`;
      return;
    }
    if (!local) { el.innerHTML = `<p class="note">The data files are not available on this copy of the atlas.</p>`; return; }
    const files = D.cities[c] || [];
    const groups = { maps: "Maps (GeoTIFF)", vectors: "Vectors", validation: "Checked sample labels", imagery: "Processed satellite imagery" };
    el.innerHTML = Object.entries(groups).map(([g, n]) => {
      const fs = files.filter((f) => f.group === g);
      return fs.length ? `<h4>${n}</h4>` + fs.map((f) => `<a href="${D.base}${f.path}" download><span>${esc(f.name)}</span><span>${size(f.bytes)}</span></a>`).join("") : "";
    }).join("") + (D.shared ? `<h4>All cities</h4>` + D.shared.map((f) => `<a href="${D.base}${f.path}" download><span>${esc(f.name)}</span><span>${size(f.bytes)}</span></a>`).join("") : "");
  }
  // base URL of the GitHub release, worked out from the github.io address
  function releaseBase(D) {
    if (!D.release) return null;
    if (D.release.base) return D.release.base;
    const h = location.hostname;
    if (!h.endsWith(".github.io")) return null;
    const user = h.slice(0, -".github.io".length);
    const repo = location.pathname.split("/").filter(Boolean)[0] || h;
    return `https://github.com/${user}/${repo}/releases/download/${D.release.tag}/`;
  }
  // download the district table of the current city as CSV
  async function districtCsv() {
    const c = $("#dl-city").value;
    const gj = await get(`data/${c}/districts.geojson`);
    const cols = ["name", "area_km2"].concat(...YEARS.map((y) => [`b${y}`, `d${y}`, `c${y}`]));
    const head = ["district", "area_km2"].concat(...YEARS.map((y) => [`built_km2_${y}`, `deprived_km2_${y}`, `core_informal_km2_${y}`]));
    const lines = [head.join(",")].concat(gj.features.map((f) => cols.map((k) => { const v = f.properties[k]; return typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : v; }).join(",")));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    a.download = `${c}_districts_2017_2026.csv`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  // short message at the bottom of the screen
  function toast(t) { const el = $("#toast"); el.textContent = t; el.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove("show"), 2500); }

  // ------------------------------------------------------------------ boot
  // Start-up: load cities.json, build the header, legend and controls, then open the view in the address.
  async function boot() {
    try { META = await get("data/cities.json"); } catch (e) {
      document.body.insertAdjacentHTML("beforeend", `<div class="toast show">Could not load the data. Start the atlas with serve.py and open the address it prints.</div>`);
      return;
    }
    YEARS = META.epochs;
    const start = readHash();

    // header
    const sel = $("#city-select");
    [["development", "Development site"], ["test", "Checked against labels"], ["unlabelled", "Not yet checked"]].forEach(([r, n]) => {
      const og = document.createElement("optgroup"); og.label = n;
      META.cities.filter((c) => c.role === r).forEach((c) => og.appendChild(new Option(`${c.name}, ${c.country}`, c.id)));
      sel.appendChild(og);
    });
    sel.addEventListener("change", () => openCity(sel.value));
    $("#years").innerHTML = YEARS.map((y) => `<button role="radio" data-y="${y}" aria-checked="${y === S.year}">${y}</button>`).join("");
    $$("#years button").forEach((b) => b.addEventListener("click", () => { stopPlay(); setYear(+b.dataset.y); }));
    $("#home-link").addEventListener("click", (e) => { e.preventDefault(); goHome(); });

    // legend card
    $("#measures").innerHTML = Object.entries(MEASURES).map(([k, m]) => `<button role="radio" data-m="${k}" aria-checked="${k === S.measure}">${esc(m.label)}</button>`).join("");
    $$("#measures button").forEach((b) => b.addEventListener("click", () => {
      S.measure = b.dataset.m;
      $$("#measures button").forEach((x) => x.setAttribute("aria-checked", x === b));
      computeBreaks(); drawScale(); restyle(); renderSide(); saveHash();
      if (S.measure === "change" && S.year === 2017) toast("Pick a later year to see change since 2017");
    }));
    $("#lc-toggle").addEventListener("click", () => {
      const open = $("#legend-card").classList.toggle("open");
      $("#lc-toggle").setAttribute("aria-expanded", open);
    });
    $$(".view button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view === "pixels")));
    [["cls", "#r-cls"], ["core", "#r-core"], ["prob", "#r-prob"]].forEach(([k, sel]) => {
      $(sel).checked = S.rl[k];
      $(sel).addEventListener("change", (e) => { S.rl[k] = e.target.checked; syncDetail(); });
    });
    $("#r-op").addEventListener("input", (e) => { S.rop = e.target.value / 100; Object.values(detail).forEach((l) => l && l.setOpacity(S.rop)); });
    $("#cells").addEventListener("change", (e) => { S.cells = e.target.checked; syncCells(); });
    $$(".bm button").forEach((b) => b.addEventListener("click", () => setBase(b.dataset.bm)));
    $("#play").addEventListener("click", () => (playT ? stopPlay() : startPlay()));

    // dialogs
    const dl = $("#dl-city");
    META.cities.forEach((c) => dl.appendChild(new Option(c.name, c.id)));
    dl.addEventListener("change", drawDownloads);
    $("#dl-csv").addEventListener("click", districtCsv);
    $$("[data-open]").forEach((b) => b.addEventListener("click", () => {
      if (b.dataset.open === "downloads") { dl.value = S.city || "accra"; drawDownloads(); }
      $(`#dlg-${b.dataset.open}`).showModal();
    }));
    $$("dialog").forEach((d) => d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));

    // keyboard: arrows change year, Esc goes up one level
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("input, select, textarea") || $("dialog[open]")) return;
      if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && CITY) {
        const i = YEARS.indexOf(S.year) + (e.key === "ArrowRight" ? 1 : -1);
        if (i >= 0 && i < YEARS.length) { stopPlay(); setYear(YEARS[i]); }
        e.preventDefault();
      }
      if (e.key === "Escape") { if (S.district) selectDistrict(null, true); else if (CITY) goHome(); }
    });

    setBase(S.bm);
    await buildHome();
    if (start && META.cities.some((c) => c.id === start)) await openCity(start, { keepDistrict: true });
    else { S.district = null; goHome(); if (!localStorage.getItem("isa-seen")) { $("#dlg-help").showModal(); localStorage.setItem("isa-seen", "1"); } }
  }
  boot();
})();
