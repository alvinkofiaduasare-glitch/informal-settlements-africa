// Copyright (c) 2026 Alvin Kofi Adu-Asare
// SPDX-License-Identifier: MIT
// Builds the seminar deck with pptxgenjs. Run figure scripts first: chips.py, maps.py.
// Stage 19. Run from presentation/: node build.js  ->  seminar.pptx (18 slides with speaker notes).
// Then python animate.py seminar.pptx seminar.pptx adds transitions and click builds.
// Images are read from presentation/img/. Shapes named anim<N>_... are animated by animate.py.
const pptxgen = require("pptxgenjs");
const React = require("react");
const RDS = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
// optional helper that writes THEME colours into the deck; skipped if not found
let applyTheme = async () => {};
try { ({ applyTheme } = require(process.env.APPLY_THEME_JS || "./apply_theme.js")); } catch (e) { /* theme colours are optional */ }

// theme name, fonts and colour slots written into the .pptx
const THEME = {
  name: "Informal Settlements",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2421", lt1: "FFFFFF", dk2: "18201D", lt2: "F2F1EC",
    accent1: "008C7E", accent2: "C4472B", accent3: "D9962B", accent4: "3F6FA8",
    accent5: "8A9199", accent6: "6B6F69", hlink: "008C7E", folHlink: "6B6F69",
  },
};
// colours used directly on shapes (hex without #)
const H = { ink: "1F2421", dark: "18201D", paper: "F2F1EC", teal: "008C7E", terra: "C4472B", amber: "D9962B", blue: "3F6FA8", grey: "8A9199", muted: "6B6F69", grid: "E3E2DC", white: "FFFFFF", slate: "9AA7B2", sage: "7FA36B" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Pattern travels, spectra stay home";
pres.subject = "Progress seminar: methods for mapping informal settlements across African cities";
const C = pres.SchemeColor;
const path = require("path");
const IMG = path.join(__dirname, "img") + "/";

// Font Awesome icon -> PNG (base64) for addImage
async function icon(Comp, color = "FFFFFF", size = 256) {
  const svg = RDS.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// ---------- layouts ----------
const FOOT = "Methods for mapping informal settlements across African cities  |  Progress seminar, December 2026";  // footer text on every content slide
pres.defineSlideMaster({
  title: "TITLE_DARK",  // dark title slide
  background: { color: H.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.1, w: 7.4, h: 1.9, fontFace: "Cambria", fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.15, w: 7.0, h: 1.2, fontFace: "Calibri", fontSize: 20, color: "D7D9D4", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",  // dark section divider (animate.py gives it a push transition)
  background: { color: H.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.9, w: 11.9, h: 1.2, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.15, w: 11.0, h: 0.9, fontFace: "Calibri", fontSize: 20, color: "BFC3BC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_TOP",  // dark slide with the title at the top
  background: { color: H.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.5, w: 11.9, h: 0.9, fontFace: "Cambria", fontSize: 36, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",  // white content slide with footer and slide number
  background: { color: H.white },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.38, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 32, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 10, h: 0.3, fontFace: "Calibri", fontSize: 10, color: H.muted, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.02, w: 0.45, h: 0.3, fontFace: "Calibri", fontSize: 10, color: H.muted, align: "right" },
});

// ---------- helpers ----------
// add a text box with the default font, colour and no padding
const TX = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: "Calibri", color: H.ink, margin: 0, valign: "top" }, o));
// shared chart styling: muted axes, light grid, theme body font
const chartBase = (title) => ({
  showTitle: false, catAxisLabelColor: H.muted, valAxisLabelColor: H.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 12, dataLabelColor: H.ink,
  valGridLine: { color: H.grid, size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: false, valAxisLineShow: false,
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H.ink,
});
// grey italic subtitle under a slide title
function kicker(s, text, y = 1.18) { TX(s, text, { x: 0.6, y, w: 12.1, h: 0.4, fontSize: 16, color: H.muted, italic: true }); }
// rounded background card
function card(s, x, y, w, h, fill, name) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12, objectName: name }); }

// Build the slides in order (each "// N" below is one slide), then save and apply the theme.
(async () => {
  const ic = {
    ref: await icon(fa.FaUserCheck), val: await icon(fa.FaThLarge), chg: await icon(fa.FaChartLine), tr: await icon(fa.FaGlobeAfrica),
    bld: await icon(fa.FaBuilding, H.teal), road: await icon(fa.FaRoad, H.teal), lay: await icon(fa.FaLayerGroup, H.teal), map: await icon(fa.FaMapMarkedAlt, H.teal),
    check: await icon(fa.FaCheck, H.teal), next: await icon(fa.FaArrowRight, H.terra), eye: await icon(fa.FaEye, H.teal),
  };

  // 1 Title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  s.addText("Pattern travels, spectra stay home", { placeholder: "title" });
  s.addText("How we arrived at a method for mapping informal settlements across African cities", { placeholder: "body" });
  TX(s, "Progress seminar  |  December 2026", { x: 0.7, y: 6.3, w: 7, h: 0.4, fontSize: 14, color: H.slate });
  s.addImage({ path: IMG + "africa_locator_dark.png", x: 8.3, y: 0.55, w: 4.5, h: 4.95, objectName: "africa" });
  TX(s, [{ text: "★ ", options: { color: H.terra } }, { text: "development city    ", options: { color: "BFC3BC" } }, { text: "● ", options: { color: H.white } }, { text: "labelled test city    ", options: { color: "BFC3BC" } }, { text: "○ ", options: { color: H.slate } }, { text: "mapped only", options: { color: "BFC3BC" } }], { x: 8.3, y: 5.75, w: 4.6, h: 0.35, fontSize: 12 });
  s.addNotes("Good morning. This is a progress report, and I want to spend most of it on how we got to the method, not on Accra's numbers. The title is the main finding in six words: what a model learns from the layout of buildings carries from one African city to another; what it learns from colour does not. I'll show you how we found that out, step by step, and where the work stands.");

  // 2 Question
  pres.addSection({ title: "The question" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The question" });
  s.addText("What we set out to answer", { placeholder: "title" });
  TX(s, "Which open-data method can estimate where informal settlements are in African cities, how large they are, and whether they are growing?", { x: 0.6, y: 1.55, w: 4.9, h: 2.4, fontFace: "Cambria", fontSize: 24, color: H.ink });
  TX(s, "Since 2017, at three-year steps: 2017, 2020, 2023, 2026. Free data only.", { x: 0.6, y: 4.25, w: 4.7, h: 0.9, fontSize: 16, color: H.muted });
  const weak = [
    ["Who draws the labels?", "Most slum maps are tested on labels made by the same team that trained them.", ic.ref],
    ["How is accuracy measured?", "Random test points next to training points flatter the model.", ic.val],
    ["How is change measured?", "Maps from two years are subtracted as if each were exact.", ic.chg],
    ["Does it work elsewhere?", "Models built in one city are applied across a continent untested.", ic.tr],
  ];
  weak.forEach((w, i) => {
    const y = 1.55 + i * 1.32;
    card(s, 6.0, y, 6.7, 1.12, H.paper, `anim${i + 1}_card`);
    s.addShape(pres.shapes.OVAL, { x: 6.25, y: y + 0.24, w: 0.64, h: 0.64, fill: { color: H.terra }, line: { color: H.terra }, objectName: `anim${i + 1}_dot` });
    s.addImage({ data: w[2], x: 6.41, y: y + 0.4, w: 0.32, h: 0.32, objectName: `anim${i + 1}_ic` });
    TX(s, w[0], { x: 7.15, y: y + 0.16, w: 5.4, h: 0.36, fontSize: 17, bold: true, objectName: `anim${i + 1}_h` });
    TX(s, w[1], { x: 7.15, y: y + 0.54, w: 5.4, h: 0.5, fontSize: 14, color: H.muted, objectName: `anim${i + 1}_t` });
  });
  s.addNotes("The question is simple to state. The literature makes it hard to answer, for four reasons. I'll click through them. Labels usually come from the modellers. Accuracy is measured on points that sit next to training data. Change is read by subtracting maps. And transfer to new cities is assumed rather than tested. Every design choice you'll see answers one of these four.");

  // 3 Design
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The question" });
  s.addText("Build it in Accra, then test it somewhere else", { placeholder: "title" });
  s.addImage({ path: IMG + "africa_locator.png", x: 0.6, y: 1.35, w: 4.9, h: 5.39 });
  const steps = [
    ["1", "Develop", "Accra: every modelling choice made here, on Accra data only", H.terra],
    ["2", "Freeze", "Models, thresholds and protocol fixed before any test city was labelled", H.ink],
    ["3", "Test", "Six cities, each with its own 500-cell blind sample labelled by two interpreters", H.teal],
    ["4", "Adapt", "Compare four ways of using other cities' and local labels", H.blue],
  ];
  steps.forEach((st, i) => {
    const y = 1.5 + i * 1.3;
    s.addShape(pres.shapes.OVAL, { x: 6.1, y, w: 0.78, h: 0.78, fill: { color: st[3] }, line: { color: st[3] }, objectName: `anim${i + 1}_n` });
    TX(s, st[0], { x: 6.1, y: y + 0.12, w: 0.78, h: 0.55, fontSize: 22, bold: true, color: H.white, align: "center", valign: "middle", fontFace: "Cambria", objectName: `anim${i + 1}_nt` });
    TX(s, st[1], { x: 7.15, y: y + 0.02, w: 5.5, h: 0.4, fontSize: 19, bold: true, objectName: `anim${i + 1}_h` });
    TX(s, st[2], { x: 7.15, y: y + 0.44, w: 5.5, h: 0.6, fontSize: 15, color: H.muted, objectName: `anim${i + 1}_t` });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: 6.49, y: y + 0.82, w: 0, h: 0.44, line: { color: "C9C8C1", width: 1.5 } });
  });
  TX(s, "Kano, Tamale and Monrovia are mapped and their samples drawn, kept back for the next round.", { x: 6.1, y: 6.45, w: 6.6, h: 0.4, fontSize: 13, italic: true, color: H.muted });
  s.addNotes("The design has two stages and the order matters. Everything was decided in Accra. Then we froze it and only then labelled the test cities, Kumasi, Lagos, Nairobi, Dar es Salaam, Cape Town and Juba. A method tuned while looking at its test cities can't claim a transfer result. Juba is our data-poor case. Kano, Tamale and Monrovia are mapped but not yet labelled.");

  // 4 Unit
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The question" });
  s.addText("Everything is judged on a 100 m cell", { placeholder: "title" });
  s.addImage({ path: IMG + "s2_informal_W0248.png", x: 0.6, y: 1.45, w: 4.3, h: 4.3 });
  TX(s, "Sentinel-2, 10 m pixels. The white square is one cell: 10 × 10 pixels, 1 hectare.", { x: 0.6, y: 5.9, w: 4.3, h: 0.7, fontSize: 13, color: H.muted });
  const why = [["A dwelling is smaller than a pixel", "Roofs of 20–40 m² sit inside one 10 m pixel. What the satellite sees is the texture of many roofs, so we need a patch of pixels."], ["Errors of a few metres stop mattering", "Image alignment and interpreter error are small next to 100 m."], ["It matches IDEAMAPS", "The deprived-area grid in use across the region, so results compare cell for cell."]];
  why.forEach((w, i) => {
    TX(s, w[0], { x: 5.35, y: 1.5 + i * 1.08, w: 3.6, h: 0.35, fontSize: 16, bold: true, objectName: `anim1_w${i}` });
    TX(s, w[1], { x: 5.35, y: 1.86 + i * 1.08, w: 3.6, h: 0.7, fontSize: 13, color: H.muted, objectName: `anim1_x${i}` });
  });
  s.addChart(pres.charts.BAR, [{ name: "Informal settlement cells kept", labels: ["100 m", "200 m", "300 m", "500 m"], values: [100, 74, 74, 65] }], Object.assign(chartBase(), {
    x: 9.3, y: 1.75, w: 3.45, h: 3.9, barDir: "col", chartColors: [H.amber], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 115, showLegend: false, barGapWidthPct: 45, objectName: "anim2_chart",
  }));
  TX(s, "Coarser cells lose the small settlements", { x: 9.3, y: 1.4, w: 3.45, h: 0.35, fontSize: 14, bold: true, objectName: "anim2_ct" });
  TX(s, "Share of 2023 informal settlement cells that survive majority aggregation", { x: 9.3, y: 5.7, w: 3.45, h: 0.6, fontSize: 12, color: H.muted, objectName: "anim2_cn" });
  s.addNotes("Before any model, we fixed the unit. One hectare, ten by ten Sentinel pixels. A shack is smaller than a pixel, so the signal is texture across many pixels. On the right is why we didn't go coarser: at 200 metres a quarter of the informal settlement cells vanish, at 500 metres a third, and the ones that vanish are the small coastal pockets that matter most.");

  // 5 Classes screenshots
  pres.addSection({ title: "Building the method in Accra" });
  s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Building the method in Accra" });
  s.addText("Part 1  |  Building the method in Accra", { placeholder: "title" });
  s.addText("What are we mapping, which model, and what does it really learn?", { placeholder: "body" });
  s.addNotes("Part one is the development work in Accra.");

  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("Three classes, as the interpreters saw them", { placeholder: "title" });
  const cls = [
    ["Non-built", "Fewer than three roofed buildings", "non-built_V0008", H.sage],
    ["Formal or other built", "Planned plots, drivable roads, larger buildings", "formal_V0906", H.blue],
    ["Informal settlements", "Dense, mostly off-road, no readable plot grid, little open space", "informal_W0473", H.amber],
    ["Informal settlements at its most crowded", "Tiny roofs, footpaths only, makeshift materials", "informal_W0248", H.amber],
  ];
  cls.forEach((c, i) => {
    const x = 0.6 + i * 3.08;
    s.addImage({ path: IMG + "crop_s2_" + c[2] + ".png", x, y: 1.35, w: 2.85, h: 2.15, objectName: `anim${i + 1}_s2` });
    s.addImage({ path: IMG + "crop_fp_" + c[2] + ".png", x, y: 3.57, w: 2.85, h: 1.9, objectName: `anim${i + 1}_fp` });
    s.addShape(pres.shapes.OVAL, { x, y: 5.68, w: 0.2, h: 0.2, fill: { color: c[3] }, line: { color: c[3] }, objectName: `anim${i + 1}_d` });
    TX(s, c[0], { x: x + 0.3, y: 5.6, w: 2.55, h: 0.5, fontSize: 14, bold: true, objectName: `anim${i + 1}_n` });
    TX(s, c[1], { x: x + 0.3, y: 6.08, w: 2.55, h: 0.55, fontSize: 12, color: H.muted, objectName: `anim${i + 1}_t` });
  });
  TX(s, "Top: Sentinel-2 annual composite 2025 (what the model sees). Bottom: Google Open Buildings footprints. White square = the labelled 1 ha cell. All four are Accra cells on which both interpreters agreed in every epoch; the two on the right are both informal settlements.", { x: 0.6, y: 6.68, w: 12.1, h: 0.3, fontSize: 10, color: H.muted });
  s.addNotes("These are real sample cells from Accra where both interpreters agreed, in every year. Top row is what the model sees, a Sentinel-2 composite. Bottom row is building footprints, which is closer to what the interpreters judged on high-resolution imagery. Non-built, formal, then two cells of informal settlement, informal settlements. The third is dense with larger roofs and a faint street grid underneath. The fourth is roof against roof with no grid at all. Both count as informal settlements: the class covers the whole range from crowded unplanned quarters to the most makeshift settlements.");

  // 6 informal settlement definition
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("What counts as an informal settlement", { placeholder: "title" });
  s.addImage({ path: IMG + "fp_informal_W0197.png", x: 0.6, y: 1.4, w: 3.0, h: 3.0, objectName: "anim1_a" });
  s.addImage({ path: IMG + "fp_informal_W0070.png", x: 3.75, y: 1.4, w: 3.0, h: 3.0, objectName: "anim1_b" });
  TX(s, "Informal settlements, Accra Metropolitan", { x: 0.6, y: 4.5, w: 3.0, h: 0.3, fontSize: 12, color: H.muted, objectName: "anim1_ac" });
  TX(s, "Informal settlements, La-Nkwantanang-Madina", { x: 3.75, y: 4.5, w: 3.0, h: 0.35, fontSize: 12, color: H.muted, objectName: "anim1_bc" });
  card(s, 7.2, 1.4, 5.5, 1.9, H.paper, "anim2_c1");
  TX(s, [{ text: "Informal settlements", options: { bold: true, color: "9A6A12", fontSize: 18, breakLine: true } }, { text: "3 of 5 over half the built area: roofs cover >50% with gaps under 3 m; most buildings off a 4 m road; no readable plot grid; small 1–2 storey mixed roofs; <10% open space.", options: { fontSize: 14 } }], { x: 7.45, y: 1.58, w: 5.05, h: 1.6, objectName: "anim2_t1" });
  card(s, 7.2, 3.5, 5.5, 1.9, H.paper, "anim3_c2");
  TX(s, [{ text: "One class, not two", options: { bold: true, color: H.ink, fontSize: 18, breakLine: true } }, { text: "A narrower visual definition of informal settlement was tried. Interpreters agreed on it less and no model passed F1 0.63, so it was dropped. Every such cell counts as informal settlements.", options: { fontSize: 14 } }], { x: 7.45, y: 3.68, w: 5.05, h: 1.6, objectName: "anim3_t2" });
  TX(s, "Informal settlement takes in informal settlements as well as old compound-house quarters, extended estates and dense trading areas.", { x: 0.6, y: 5.2, w: 6.2, h: 0.9, fontSize: 15, italic: true, color: H.ink });
  s.addNotes("This definition came out of the work, not in at the start. I'll come back to why. A cell is informal settlements when three of five conditions hold over half its built area: dense roofs, no car access, no plot grid, small low-rise structures, little open space. We also tried a narrower visual definition of informal settlement. People agreed on it less and no model got past 0.63, so we dropped it and count those cells as informal settlements.");

  // 7 Silver reference
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("Step 1  |  A training reference built from building form", { placeholder: "title" });
  kicker(s, "No open, recent slum map of Accra exists, so we built one from footprints, roads and heights");
  const flow = [
    [ic.bld, "2.52 million footprints", "Google Open Buildings v3 and 2.5D heights"],
    [ic.road, "Roads and access", "OpenStreetMap roads, IDEAMAPS road-access layer"],
    [ic.lay, "13 indicators per cell", "Roof size, density, spacing, disorder, distance to road"],
    [ic.map, "37 known neighbourhoods", "15 informal, 22 planned, from the literature"],
  ];
  flow.forEach((f, i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.95, 2.85, 2.35, H.paper, `anim1_f${i}`);
    s.addImage({ data: f[0], x: x + 0.25, y: 2.2, w: 0.5, h: 0.5, objectName: `anim1_i${i}` });
    TX(s, f[1], { x: x + 0.25, y: 2.85, w: 2.4, h: 0.6, fontSize: 16, bold: true, objectName: `anim1_h${i}` });
    TX(s, f[2], { x: x + 0.25, y: 3.45, w: 2.4, h: 0.8, fontSize: 13, color: H.muted, objectName: `anim1_t${i}` });
  });
  TX(s, "0.85", { x: 0.6, y: 4.65, w: 2.6, h: 1.1, fontFace: "Cambria", fontSize: 60, bold: true, color: H.teal, objectName: "anim2_big" });
  TX(s, "leave-one-neighbourhood-out AUC of the logistic model that turns the 13 indicators into an informality probability", { x: 3.2, y: 4.85, w: 4.4, h: 0.9, fontSize: 14, color: H.muted, objectName: "anim2_bt" });
  TX(s, [{ text: "We called it a silver reference: ", options: { bold: true } }, { text: "complete and repeatable, but drawn by no person. It trains and compares models. It never judges the final maps." }], { x: 8.0, y: 4.75, w: 4.7, h: 1.4, fontSize: 15, objectName: "anim3_note" });
  s.addNotes("Step one was a training reference. There's no open slum map of Accra, so we built one from building form. Two and a half million footprints, roads, heights, thirteen indicators per cell, and a logistic model calibrated on 37 neighbourhoods the literature already describes. It ranks cells well, AUC 0.85. We called it silver because nobody drew it. That label turns out to matter.");

  // 8 Classifiers
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("Step 2  |  Six classifiers, identical spatial folds", { placeholder: "title" });
  kicker(s, "Informal F1, 2023, out of fold on 3.2 km blocks, against the silver reference");
  const mods = ["Random forest", "U-Net, small, CPU", "Logistic regression", "U-Net, ResNet-34, GPU", "XGBoost", "SVM", "XGBoost + U-Net"];
  const f1 = [0.70, 0.73, 0.73, 0.768, 0.775, 0.78, 0.793];
  s.addChart(pres.charts.BAR, [{ name: "F1", labels: mods, values: f1 }], Object.assign(chartBase(), {
    x: 0.6, y: 1.7, w: 7.4, h: 5.0, barDir: "bar", chartColors: [H.grey, H.grey, H.grey, H.teal, H.grey, H.grey, H.ink], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0.5, valAxisMaxVal: 0.85, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 40, catAxisLabelFontSize: 13,
  }));
  const take = [["Blocks, not points", "Test cells never share a 3.2 km block with training cells, in any year."], ["Deep is not automatically better", "The small U-Net lost to XGBoost. The pretrained one matched it, with almost no area bias."], ["They err in different places", "Averaging the two beat both."]];
  take.forEach((t, i) => {
    TX(s, t[0], { x: 8.5, y: 1.85 + i * 1.55, w: 4.2, h: 0.4, fontSize: 17, bold: true, objectName: `anim${i + 1}_h` });
    TX(s, t[1], { x: 8.5, y: 2.27 + i * 1.55, w: 4.2, h: 0.9, fontSize: 14, color: H.muted, objectName: `anim${i + 1}_t` });
  });
  s.addNotes("Step two, model choice. Six models, same folds, same cells. Spatial blocks of 3.2 km because informal labels are autocorrelated out to a few kilometres. Gradient boosting led the classical models. The small U-Net trained from scratch lost. The pretrained ResNet-34 U-Net, trained on a laptop GPU, matched XGBoost, and averaging the two was best. Remember the teal bar; it comes back later.");

  // 9 Through time
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("Step 3  |  Teach the model several years at once", { placeholder: "title" });
  kicker(s, "Informal F1 by year, XGBoost against stable-cell labels");
  s.addChart(pres.charts.BAR, [
    { name: "Trained on 2023 only", labels: ["2017", "2020", "2023"], values: [0.61, 0.62, 0.78] },
    { name: "Trained on 2017 + 2020 + 2023", labels: ["2017", "2020", "2023"], values: [0.65, 0.68, 0.78] },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.7, w: 7.2, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [H.grey, H.teal], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0.4, valAxisMaxVal: 0.85, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: true, legendPos: "t", barGapWidthPct: 60, catAxisLabelFontSize: 14,
  }));
  TX(s, "Why it drifts", { x: 8.3, y: 1.85, w: 4.4, h: 0.4, fontSize: 17, bold: true, objectName: "anim1_h" });
  TX(s, "Composites change from year to year. Sentinel-1B failed in December 2021, halving radar dates for 2023. A one-year model read those shifts as change: 145, 178, then 132 km².", { x: 8.3, y: 2.27, w: 4.4, h: 1.5, fontSize: 14, color: H.muted, objectName: "anim1_t" });
  TX(s, "What we do", { x: 8.3, y: 4.0, w: 4.4, h: 0.4, fontSize: 17, bold: true, objectName: "anim2_h" });
  TX(s, "Normalise each year to 2023 on unchanged built cells, fit the 2026 quarterly-to-annual correction on land only, and train on all years with each block in the same fold.", { x: 8.3, y: 4.42, w: 4.4, h: 1.5, fontSize: 14, color: H.muted, objectName: "anim2_t" });
  s.addNotes("Step three. A model trained on one year doesn't hold across years. The images themselves shift: processing changes, the loss of Sentinel-1B. A 2023-only model gave an informal area that went up and down by 40 square kilometres. Pooling years fixed most of it. One more lesson from the transfer work: fit the 2026 correction on land only. With sea pixels in, Cape Town's 2026 map quadrupled.");

  // 10 Turning point (dark)
  s = pres.addSlide({ masterName: "DARK_TOP", sectionTitle: "Building the method in Accra" });
  s.addText("The turning point", { placeholder: "title" });
  TX(s, "0.93", { x: 0.7, y: 2.0, w: 5.5, h: 1.6, fontFace: "Cambria", fontSize: 96, bold: true, color: H.white, objectName: "anim1_a" });
  TX(s, "kappa of the best model against the silver reference", { x: 0.7, y: 3.75, w: 5.2, h: 0.8, fontSize: 18, color: "BFC3BC", objectName: "anim1_b" });
  TX(s, "< 1 in 3", { x: 7.0, y: 2.0, w: 5.8, h: 1.6, fontFace: "Cambria", fontSize: 96, bold: true, color: "E87A5D", objectName: "anim2_a" });
  TX(s, "of its ‘informal’ cells confirmed by two interpreters labelling blind", { x: 7.0, y: 3.75, w: 5.6, h: 0.8, fontSize: 18, color: "BFC3BC", objectName: "anim2_b" });
  TX(s, "Both numbers are correct. The model had learned the silver definition faithfully, and that definition was wider than what a person calls informal on the ground. Without a blind human reference we would never have seen it.", { x: 0.7, y: 5.1, w: 11.9, h: 1.2, fontSize: 18, color: H.white, objectName: "anim3_c" });
  s.addNotes("This is the slide I'd most like you to remember. Against our own reference the model scored kappa 0.93. Then two interpreters labelled 1,830 cells blind, for four years each, and they confirmed fewer than a third of the cells the model called informal. Nothing was broken. The reference had quietly drifted towards density, and the models followed it. Most published slum maps only ever see the first number.");

  // 11 One target
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("So we widened the target", { placeholder: "title" });
  s.addImage({ path: IMG + "map_accra_2023.png", x: 6.55, y: 1.3, w: 6.15, h: 5.26 });
  TX(s, [{ text: "■ ", options: { color: "E0A030" } }, { text: "informal settlements   ", options: {} }, { text: "■ ", options: { color: H.slate } }, { text: "formal or other built", options: {} }], { x: 6.55, y: 6.6, w: 6.15, h: 0.3, fontSize: 12, color: H.muted });
  s.addTable([
    [{ text: "", options: {} }, { text: "Interpreters agree (F1)", options: { bold: true } }, { text: "Map accuracy (F1)", options: { bold: true } }],
    [{ text: "Informal settlements", options: { bold: true, color: "9A6A12" } }, "0.85", "0.68–0.79"],
  ], { x: 0.6, y: 1.5, w: 5.6, colW: [1.7, 2.0, 1.9], fontFace: "Calibri", fontSize: 15, color: H.ink, border: { type: "solid", pt: 0.75, color: H.grid }, fill: { color: H.white }, rowH: 0.55, valign: "middle", objectName: "anim1_tab" });
  TX(s, "We moved from what a person calls informal to informal settlements: five indicators of crowding, access and layout. Two people apply it the same way, and the informal settlement map reaches about 80% of the agreement between them.", { x: 0.6, y: 2.75, w: 5.6, h: 1.3, fontSize: 15, objectName: "anim2_t" });
  TX(s, "A narrower visual definition, refitted on the interpreters' own labels, still topped out near 0.6. It was dropped; its cells count as informal settlements.", { x: 0.6, y: 4.25, w: 5.6, h: 1.3, fontSize: 15, color: H.muted, objectName: "anim3_t" });
  TX(s, "Accra, 2023", { x: 6.75, y: 1.45, w: 2.5, h: 0.35, fontSize: 13, bold: true, color: H.ink });
  s.addNotes("So we changed the target to one that people and satellites can both see. Informal settlements, informal settlements, is what two interpreters agree on, F1 0.85 between them, and the map reaches 0.68 to 0.79. The narrower visual definition was hard for people as well as machines: even a model trained on the interpreters' own labels stayed around 0.6. The map shows informal settlements for Accra in 2023.");

  // 12 Change
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Building the method in Accra" });
  s.addText("Step 4  |  Change comes from the sample, not the map", { placeholder: "title" });
  kicker(s, "Accra, net change 2017–2026 (km²): map differencing against paired interpreter labels");
  s.addChart(pres.charts.BAR, [
    { name: "Subtracting the maps", labels: ["Built-up land", "Informal settlements"], values: [632, 48] },
    { name: "Paired sample estimate", labels: ["Built-up land", "Informal settlements"], values: [274, 4.6] },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.7, w: 7.2, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [H.grey, H.teal], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0",
    valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 700, showLegend: true, legendPos: "t", barGapWidthPct: 60, catAxisLabelFontSize: 14,
  }));
  TX(s, "2.3×", { x: 8.3, y: 1.8, w: 2.2, h: 0.9, fontFace: "Cambria", fontSize: 48, bold: true, color: H.ink, objectName: "anim1_a" });
  TX(s, "built-up growth overstated by the maps", { x: 10.4, y: 1.95, w: 2.3, h: 0.7, fontSize: 14, color: H.muted, objectName: "anim1_b" });
  TX(s, "10×", { x: 8.3, y: 3.0, w: 2.2, h: 0.9, fontFace: "Cambria", fontSize: 48, bold: true, color: H.terra, objectName: "anim2_a" });
  TX(s, "Informal settlement growth overstated by the maps", { x: 10.4, y: 3.15, w: 2.3, h: 0.7, fontSize: 14, color: H.muted, objectName: "anim2_b" });
  TX(s, "A few per cent of error in each year is as big as any real change in a class that covers 2–10% of the land. Labelling the same cells in every year cancels it out.", { x: 8.3, y: 4.35, w: 4.4, h: 1.8, fontSize: 15, objectName: "anim3_t" });
  TX(s, "Sample informal settlement change: +4.6 ± 8.0 km² (consensus); built-up +274 ± 58 km².", { x: 0.6, y: 6.6, w: 7.2, h: 0.3, fontSize: 11, color: H.muted });
  s.addNotes("Step four, change. Subtract the 2017 map from the 2026 map and Accra gains 632 square kilometres of built land and 48 of informal settlements. Label the same cells in both years and you get 274 and about 5. Most of the informal settlement gain on the maps was not real. The reason is arithmetic: small yearly errors in a rare class add up to large fake trends. So maps show where; samples say how much and how fast.");

  // 13 Section 2
  pres.addSection({ title: "Testing it across Africa" });
  s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Testing it across Africa" });
  s.addText("Part 2  |  Testing it across Africa", { placeholder: "title" });
  s.addText("Six cities, 3,000 blind cells, four ways to adapt", { placeholder: "body" });
  s.addNotes("Part two. We froze the Accra chain and took it to six cities.");

  // 14 Transfer
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Testing it across Africa" });
  s.addText("Step 5  |  Pattern travels, spectra stay home", { placeholder: "title" });
  kicker(s, "Informal settlement F1 with the Accra models applied unchanged (consensus labels, mean of four years)");
  const cities = ["Kumasi", "Lagos", "Nairobi", "Cape Town", "Juba", "Dar es Salaam"];
  s.addChart(pres.charts.BAR, [
    { name: "XGBoost (spectral statistics per cell)", labels: cities, values: [0.70, 0.56, 0.47, 0.26, 0.26, 0.17] },
    { name: "U-Net (10 m spatial pattern)", labels: cities, values: [0.68, 0.65, 0.54, 0.60, 0.52, 0.57] },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.7, w: 8.2, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [H.grey, H.teal], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11,
    valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: true, legendPos: "t", barGapWidthPct: 50, catAxisLabelFontSize: 13,
  }));
  TX(s, "West Africa", { x: 9.2, y: 1.85, w: 3.5, h: 0.4, fontSize: 17, bold: true, objectName: "anim1_h" });
  TX(s, "Both models hold in Kumasi and Lagos, close to Accra's own range.", { x: 9.2, y: 2.27, w: 3.5, h: 0.8, fontSize: 14, color: H.muted, objectName: "anim1_t" });
  TX(s, "Beyond it", { x: 9.2, y: 3.3, w: 3.5, h: 0.4, fontSize: 17, bold: true, objectName: "anim2_h" });
  TX(s, "XGBoost falls to 0.17–0.26. The U-Net keeps 0.52–0.68 everywhere.", { x: 9.2, y: 3.72, w: 3.5, h: 0.8, fontSize: 14, color: H.muted, objectName: "anim2_t" });
  TX(s, "Why", { x: 9.2, y: 4.75, w: 3.5, h: 0.4, fontSize: 17, bold: true, objectName: "anim3_h" });
  TX(s, "Soil, roofing and haze change a city's colour. The geometry of crowding changes far less.", { x: 9.2, y: 5.17, w: 3.5, h: 1.0, fontSize: 14, color: H.muted, objectName: "anim3_t" });
  s.addNotes("This is the result that gave the talk its title. In Kumasi and Lagos both Accra models hold up. Go east or south and XGBoost collapses, down to 0.17 in Dar es Salaam. The U-Net, which looks at the arrangement of roofs and lanes at 10 metres, keeps between 0.52 and 0.68 everywhere. Colour is local. Pattern travels. Built-up land, by the way, transferred well everywhere, F1 0.73 to 0.95.");

  // 15 Labels
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Testing it across Africa" });
  s.addText("Step 6  |  A few dozen local labels do most of the work", { placeholder: "title" });
  kicker(s, "Mean informal settlement F1 across six cities, pooled model from the other cities plus n local cells");
  s.addChart(pres.charts.LINE, [{ name: "Pooled + local", labels: ["0", "25", "50", "100", "200", "~400"], values: [0.60, 0.61, 0.63, 0.64, 0.66, 0.66] }], Object.assign(chartBase(), {
    x: 0.6, y: 1.7, w: 6.6, h: 4.8, chartColors: [H.teal], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 9, showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0.5, valAxisMaxVal: 0.7, valAxisLabelFormatCode: "0.00", showLegend: false, catAxisTitle: "Local labelled cells", showCatAxisTitle: true, catAxisTitleFontSize: 12, catAxisTitleColor: H.muted,
  }));
  TX(s, "Accra model as is: 0.54", { x: 0.9, y: 6.45, w: 5, h: 0.3, fontSize: 12, color: H.muted });
  s.addTable([
    [{ text: "Arm", options: { bold: true } }, { text: "Mean informal settlement F1", options: { bold: true, align: "right" } }],
    ["Accra model as is", { text: "0.54", options: { align: "right" } }],
    ["Other five cities only", { text: "0.60", options: { align: "right" } }],
    ["Local labels only", { text: "0.67", options: { align: "right" } }],
    ["Other cities + local", { text: "0.66", options: { align: "right" } }],
  ], { x: 7.7, y: 1.8, w: 5.0, colW: [3.3, 1.7], fontFace: "Calibri", fontSize: 15, color: H.ink, border: { type: "solid", pt: 0.75, color: H.grid }, rowH: 0.5, valign: "middle", objectName: "anim1_tab" });
  TX(s, "Dar es Salaam: 0.34 as is, 0.67 with just 25 local cells. Those cells come out of the validation sample, so adapting and checking a city is one piece of work.", { x: 7.7, y: 4.65, w: 5.0, h: 1.5, fontSize: 15, objectName: "anim2_t" });
  s.addNotes("How many labels does a new city need? Pooling the other cities alone lifts the mean from 0.54 to 0.60, with no local labels at all. Then the curve is steep at the start and flat after: 25 cells, 50 cells get you most of the way. Dar es Salaam goes from 0.34 to 0.67 with 25 cells. Juba is the exception; its fabric is sparse and low on bare ground, and it sits near 0.5 whatever we do.");

  // 16 Pooled maps
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Testing it across Africa" });
  s.addText("What the pooled model maps, 2023", { placeholder: "title" });
  const ck = [["lagos", "Lagos", "236 ± 25", "267"], ["dar", "Dar es Salaam", "109 ± 24", "74"], ["capetown", "Cape Town", "53 ± 9", "53"], ["nairobi", "Nairobi", "29 ± 2", "63"], ["kumasi", "Kumasi", "26 ± 6", "36"], ["juba", "Juba", "15 ± 3", "16"]];
  ck.forEach((c, i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.35 + Math.floor(i / 3) * 2.8;
    s.addImage({ path: IMG + `map_${c[0]}_2023.png`, x, y, w: 2.3, h: 2.3, objectName: `anim${Math.floor(i / 3) + 1}_m${i}` });
    TX(s, c[1], { x: x + 2.45, y: y + 0.1, w: 1.6, h: 0.6, fontSize: 16, bold: true, objectName: `anim${Math.floor(i / 3) + 1}_n${i}` });
    TX(s, [{ text: "Sample: ", options: { color: H.muted } }, { text: c[2] + " km²", options: { breakLine: true } }, { text: "Map: ", options: { color: H.muted } }, { text: c[3] + " km²" }], { x: x + 2.45, y: y + 0.75, w: 1.6, h: 0.8, fontSize: 13, objectName: `anim${Math.floor(i / 3) + 1}_v${i}` });
  });
  TX(s, [{ text: "■ ", options: { color: "E0A030" } }, { text: "Informal settlements   " }, { text: "■ ", options: { color: H.slate } }, { text: "formal or other built   " }, { text: "Sample = design-based informal settlement area ± 1 SE. The pooled model was trained on these cities' labels, so map areas are a fit, not a test." }], { x: 0.6, y: 6.6, w: 12.1, h: 0.3, fontSize: 11, color: H.muted });
  s.addNotes("Here's the pooled informal settlement model on all six test cities. Next to each map is the sample estimate of informal settlement area and what the map says. Close in Cape Town and Juba, short in Dar es Salaam, about double in Nairobi, where dense formal estates look like deprived settlements. That's why area for reporting comes from the sample.");

  // 17 Protocol
  pres.addSection({ title: "Where we are" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Where we are" });
  s.addText("The method we now recommend", { placeholder: "title" });
  const proto = [
    ["Unit", "100 m grid; Sentinel-2 and Sentinel-1 every three years; normalise each year; harmonise on land only"],
    ["Targets", "Map built-up land and informal settlements"],
    ["Model", "Pooled across cities, led by a pretrained network that reads 10 m pattern; trained on several years"],
    ["Sample", "About 500 blind cells per city, two interpreters, every epoch; 25–50 of them adapt the model"],
    ["Validation", "Spatial blocks for model choice; scores against consensus and each interpreter"],
    ["Area and change", "Design-based estimates with intervals. Maps say where; samples say how much"],
  ];
  proto.forEach((p, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.15, y = 1.45 + row * 1.75;
    card(s, x, y, 5.95, 1.55, H.paper, `anim${i + 1}_c`);
    TX(s, String(i + 1), { x: x + 0.25, y: y + 0.22, w: 0.6, h: 0.8, fontFace: "Cambria", fontSize: 36, bold: true, color: H.teal, objectName: `anim${i + 1}_n` });
    TX(s, p[0], { x: x + 0.95, y: y + 0.2, w: 4.8, h: 0.4, fontSize: 17, bold: true, objectName: `anim${i + 1}_h` });
    TX(s, p[1], { x: x + 0.95, y: y + 0.62, w: 4.8, h: 0.85, fontSize: 14, color: H.muted, objectName: `anim${i + 1}_t` });
  });
  s.addNotes("Put together, this is where the method has landed. Six parts. A 100 metre grid, harmonised carefully. Two mapped targets, built-up land and informal settlements. A pooled model led by the pretrained network. A blind sample in each city that does double duty, adapting and validating. Spatial-block validation. And area and change from the sample, never from subtracting maps. For data-poor cities you skip the building-form reference entirely.");

  // 18 Progress
  s = pres.addSlide({ masterName: "DARK_TOP", sectionTitle: "Where we are" });
  s.addText("Where the work stands", { placeholder: "title" });
  const done = ["Accra chain built, four epochs, six models compared", "1,830 Accra cells labelled blind in three rounds", "Six test cities labelled and scored, four adaptation arms", "Pooled six-city informal settlement model and maps for nine cities", "Methodological report and journal draft written"];
  const next = ["Label Kano, Tamale and Monrovia (Sahel, data-poor)", "Replace example chips with very-high-resolution screenshots", "Figures for the paper; submit to Remote Sensing of Environment", "Release code, maps and labels openly"];
  TX(s, "Done", { x: 0.7, y: 1.75, w: 5.6, h: 0.5, fontSize: 22, bold: true, color: "7FD1C6", fontFace: "Cambria", objectName: "anim1_h" });
  done.forEach((d, i) => {
    s.addImage({ data: ic.check, x: 0.7, y: 2.45 + i * 0.72, w: 0.3, h: 0.3, objectName: `anim1_i${i}` });
    TX(s, d, { x: 1.15, y: 2.38 + i * 0.72, w: 5.2, h: 0.6, fontSize: 16, color: H.white, objectName: `anim1_t${i}` });
  });
  TX(s, "Next", { x: 7.0, y: 1.75, w: 5.6, h: 0.5, fontSize: 22, bold: true, color: "E87A5D", fontFace: "Cambria", objectName: "anim2_h" });
  next.forEach((d, i) => {
    s.addImage({ data: ic.next, x: 7.0, y: 2.45 + i * 0.72, w: 0.3, h: 0.3, objectName: `anim2_i${i}` });
    TX(s, d, { x: 7.45, y: 2.38 + i * 0.72, w: 5.2, h: 0.6, fontSize: 16, color: H.white, objectName: `anim2_t${i}` });
  });
  TX(s, "Questions and comments welcome.", { x: 0.7, y: 6.3, w: 11.9, h: 0.5, fontSize: 18, italic: true, color: "BFC3BC" });
  s.addNotes("To close: what's done and what's next. The method is built, tested in six cities, and written up. Next we label the three cities we held back, including a Sahelian city with compound housing, which is the obvious gap. And we'd like your views on two things: whether the informal settlement definition fits what city agencies need, and whether a 500-cell sample per city is realistic for the agencies that would use this. Thank you.");

  await pres.writeFile({ fileName: path.join(__dirname, "seminar.pptx") });
  await applyTheme(path.join(__dirname, "seminar.pptx"), THEME);
  console.log("written");
})();
