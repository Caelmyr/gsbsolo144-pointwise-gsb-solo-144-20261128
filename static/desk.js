"use strict";

const element = id => document.getElementById(id);
const state = { workspaces: [], captures: [], survey: null, current: null, spots: [], tools: {}, points: [], pixel: null, results: [], active: null, tab: "measure", batch: null, lastRegistration: null };
const labels = {
  minimum_cover:"Required wall coverage", cold_c:"Cold threshold (°C)", warm_c:"Warm threshold (°C)",
  pitch_mm:"Spacing (mm)", half_width_mm:"Half-width (mm)", support_limit:"Required support",
  margin_mm:"Margin (mm)", radius:"Neighbourhood radius", minimum:"Minimum detector jump",
  minimum_c:"Temperature threshold (°C)", expected_c:"Contact temperature (°C)", tolerance_c:"Tolerance (°C)",
  shift_x:"Horizontal shift (px)", shift_y:"Vertical shift (px)", shift_c:"Difference (°C)", weight:"Second frame opacity",
  minimum_factor:"Minimum winter factor", threshold_c:"Cold depression (°C)", minimum_area:"Minimum pixels",
  drop_c:"Minimum cooling (°C)", persistence:"Required persistence", missing_fraction:"Missing fraction", span_mm:"Section span (mm)",
  background_radius_px:"Background radius (px)", humidity_uncertainty_pct:"Humidity uncertainty (%)",
  shift_steps:"Tried whole-pixel shifts (px)", marker_tolerance_px:"Marker tolerance (px)",
  delta_c:"Re-shoot difference threshold (°C)",
};
const palettes = {
  ember:"linear-gradient(90deg,#110921,#511963,#a82d55,#e76632,#fce9a3)",
  icefire:"linear-gradient(90deg,#0a2953,#61b4de,#f5f6f1,#bb3a45,#5b0a21)",
  gray:"linear-gradient(90deg,#161719,#f8f8f8)",
  moss:"linear-gradient(90deg,#0a181a,#167053,#abc069,#f9efa7)",
};
const tabs = ["measure", "results", "exchange"];

const fetchJSON = async (url, opts = {}) => {
  const response = await fetch(url, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request did not complete.");
  return data;
};
const json = (body, method = "POST") => ({ method, headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
const capURL = (id, suffix) => "/api/captures/" + id + "/" + suffix;
const resURL = (id, suffix = "") => "/api/results/" + id + (suffix ? "/" + suffix : "");
const surveyURL = (suffix = "") => "/api/workspaces/" + state.survey.id + (suffix ? "/" + suffix : "");
const operation = () => element("operation").value;
const op = () => state.tools[operation()];
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const itemLabel = (key) => labels[key] || key.replaceAll("_", " ");
const valueLabel = value => value === null || value === undefined ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No") : typeof value === "object" ? JSON.stringify(value) : String(value);
const err = error => notice(error.message, true);

function notice(value, error = false) {
  element("notice").textContent = value;
  element("notice").classList.toggle("error", error);
}
function longDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString([], {hour12:false});
}
function option(value, title) {
  const item = make("option", title);
  item.value = value;
  return item;
}
function settings(values) {
  return new URLSearchParams(values).toString();
}
function setTools(tools) {
  state.tools = tools;
  const groups = new Map();
  const options = [];
  for (const [id, tool] of Object.entries(tools)) {
    if (!groups.has(tool.group)) {
      const group = make("optgroup");
      group.label = tool.group;
      groups.set(tool.group, group);
      options.push(group);
    }
    groups.get(tool.group).append(option(id, tool.title));
  }
  const selector = element("operation");
  selector.replaceChildren(...options);
  if (tools.region) selector.value = "region";
}
async function listSurveys() {
  const data = await fetchJSON("/api/workspaces");
  state.workspaces = data.workspaces;
  const picker = element("survey-select");
  picker.replaceChildren(option("", "Choose a survey"), ...data.workspaces.map(item => option(item.id, item.title)));
  if (state.survey) picker.value = state.survey.id;
}
async function loadSurvey(id, selected) {
  const data = await fetchJSON("/api/workspaces/" + id);
  state.survey = data.workspace;
  state.captures = data.captures;
  state.current = null;
  state.active = null;
  state.spots = [];
  element("survey-select").value = id;
  element("survey-title").textContent = data.workspace.title;
  element("survey-location").textContent = data.workspace.location || "Local survey";
  element("upload-capture").disabled = false;
  element("saved-detail").hidden = true;
  resetMarks();
  paintCaptures();
  if (state.captures.length) {
    await selectCapture(state.captures.find(item => item.id === selected) || state.captures[0]);
  } else {
    element("figure").hidden = true;
    element("empty-view").hidden = false;
    element("capture-name").textContent = "Thermal viewer";
    element("capture-info").textContent = "Upload the first radiometric capture for this survey.";
    updateFields();
  }
  await listFindings();
  remember();
}
function remember() {
  if (state.survey) localStorage.setItem("thermodesk-last", JSON.stringify({survey:state.survey.id,capture:state.current?.id}));
}
function paintCaptures() {
  const current = state.current?.id;
  const list = state.captures.map(item => {
    const button = make("button", undefined, "capture-button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(item.id === current));
    const preview = make("img");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = capURL(item.id, "view.png") + "?palette=ember";
    const desc = make("span");
    const name = make("strong", item.measurement.name);
    const timestamp = make("small", item.measurement.captured_at.substring(11,16) + " UTC · " + item.width + "×" + item.height);
    desc.append(name, timestamp);
    button.append(preview, desc);
    button.addEventListener("click", () => selectCapture(item).catch(err));
    return button;
  });
  element("capture-list").replaceChildren(...list);
}
async function selectCapture(item) {
  state.current = item;
  resetMarks();
  paintCaptures();
  element("capture-name").textContent = item.measurement.name;
  element("capture-info").textContent = longDate(item.measurement.captured_at) + " · " + item.measurement.mm_per_pixel + " mm/px · " + Math.round(item.valid_fraction * 100) + "% valid" + (item.measurement.synthetic ? " · Synthetic training capture" : "");
  const views = element("view-style");
  for (const choice of views.options) {
    if (choice.value === "visible" || choice.value === "overlay") choice.disabled = !item.has_visible;
  }
  if (views.selectedOptions[0].disabled) views.value = "surface";
  element("empty-view").hidden = true;
  element("figure").hidden = false;
  updateFields();
  showTab("measure");
  await Promise.all([paintView(), listSpots()]);
  remember();
}
async function paintView() {
  const item = state.current;
  if (!item) return;
  const view = element("view-style").value;
  const palette = element("palette").value;
  const response = await fetch(capURL(item.id,"view.png") + "?" + settings({view,palette}));
  if (!response.ok) throw new Error("The selected frame could not be displayed.");
  const blob = await response.blob();
  if (state.current?.id !== item.id || view !== element("view-style").value || palette !== element("palette").value) return;
  const image = element("capture-image");
  const fresh = URL.createObjectURL(blob);
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = fresh;
  image.src = fresh;
  const lower = response.headers.get("X-Display-Lower"), upper = response.headers.get("X-Display-Upper");
  element("scale-left").textContent = lower === null ? "Visible image" : lower + " °C";
  element("scale-right").textContent = upper === null ? "" : upper + " °C";
  element("gradient").hidden = lower === null;
  element("gradient").style.background = palettes[palette];
  drawOverlay();
}
function resetMarks() {
  state.points = [];
  state.pixel = null;
  element("clear-marks").disabled = true;
  element("save-spot").disabled = true;
  element("point-reading").textContent = "";
  element("marks-status").textContent = "";
  drawOverlay();
}
function drawOverlay() {
  const canvas = element("overlay");
  const active = state.current;
  if (!active) return;
  canvas.width = active.width;
  canvas.height = active.height;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.points.length) return;
  const coords = state.points;
  context.strokeStyle = "#a4ffe3";
  context.fillStyle = "#a4ffe330";
  context.lineWidth = Math.max(1, canvas.width / 450);
  context.beginPath();
  context.moveTo(coords[0][0], coords[0][1]);
  for (const [x,y] of coords.slice(1)) context.lineTo(x,y);
  if (op()?.drawing === "polygon" && coords.length >= 3) {
    context.closePath();
    context.fill();
  }
  context.stroke();
  for (const [x,y] of coords) {
    context.fillStyle = "#c8ffe8";
    context.beginPath();
    context.arc(x,y,Math.max(2,canvas.width / 200),0,2*Math.PI);
    context.fill();
  }
}
function pointer(event) {
  const bounds = element("overlay").getBoundingClientRect();
  const item = state.current;
  if (!item || !bounds.width || !bounds.height) return null;
  const x = Math.max(0, Math.min(item.width - 1, Math.floor((event.clientX - bounds.left) * item.width / bounds.width)));
  const y = Math.max(0, Math.min(item.height - 1, Math.floor((event.clientY - bounds.top) * item.height / bounds.height)));
  return [x,y];
}
async function pick(event) {
  const item = state.current;
  const mark = pointer(event);
  if (!mark || !item) return;
  state.pixel = mark;
  if (op().drawing !== "none") {
    if (op().drawing === "pair" && state.points.length === 2) state.points = [];
    if (state.points.length < 24) state.points.push(mark);
    element("clear-marks").disabled = !state.points.length;
    element("marks-status").textContent = state.points.length + (state.points.length === 1 ? " mark" : " marks");
    drawOverlay();
  }
  const observed = await fetchJSON(capURL(item.id,"read") + "?" + settings({x:mark[0],y:mark[1]}));
  if (state.current?.id !== item.id || state.pixel !== mark) return;
  element("point-reading").textContent = "Pixel " + mark.join(", ") + " · " + (observed.centre_c === null ? "Unmeasured" : observed.centre_c + " °C");
  element("save-spot").disabled = !observed.valid;
}
async function listSpots() {
  const item = state.current;
  if (!item) {
    element("spots").replaceChildren();
    return;
  }
  const data = await fetchJSON(capURL(item.id,"spots"));
  if (state.current?.id !== item.id) return;
  state.spots = data.spots;
  const sheet = element("spot-contact");
  sheet.hidden = !state.spots.length;
  sheet.href = capURL(item.id,"spot-sheet.png");
  element("spots").replaceChildren(...data.spots.map(spot => {
    const marker = make("div", spot.title, "spot-item");
    marker.append(make("small", spot.x + ", " + spot.y + " · " + valueLabel(spot.observed.median_c) + " °C"));
    return marker;
  }));
}
function configureField(key, initial) {
  const label = make("label", itemLabel(key), "field");
  const axes = operation() === "emitter" ? ["horizontal","vertical"] : ["rows","columns"];
  const options = {axis:axes, model:["translation","rigid","affine"], palette:Object.keys(palettes)};
  const entry = options[key] ? make("select") : make("input");
  if (options[key]) entry.append(...options[key].map(value => option(value,value)));
  if (key === "shift_steps") {
    entry.type = "text";
    entry.placeholder = "-2,-1,0,1,2";
  } else if (typeof initial === "number") {
    entry.type = "number";
    entry.step = "any";
  }
  entry.value = initial;
  entry.dataset.parameter = key;
  label.append(entry);
  return label;
}
function updateFields() {
  const tool = op();
  if (!tool) return;
  const instructions = {
    polygon: operation() === "registration"
      ? "Click vertices to circle the wall section to check; it must keep its common measured coverage. Add markers and re-shoot points in Additional parameters."
      : "Click three or more vertices to draw a measurement area. No marks selects the full frame.",
    line:"Click along the trace to add vertices. No marks uses the suggested line.",
    pair:"Click the two required locations on the image.",
    none:"Click a pixel for a temperature reading.",
  };
  element("drawing-instructions").textContent = instructions[tool.drawing];
  element("parameter-fields").replaceChildren(...Object.entries(tool.defaults).map(([field, value]) => configureField(field,value)));
  element("advanced").value = "";
  const examples = {
    mosaic: {tiles:[{x:0,y:0},{x:18,y:3}]},
    material: {regions:[{material:"glass",points:[[92,37],[231,37],[231,140],[92,140]]}]},
    registration: {
      markers:[
        {reference:[120,60], secondary_candidates:[[119,60],[120,60]]},
        {reference:[205,140], secondary_candidates:[[204,140],[205,140]]},
      ],
      check_points:[{title:"Saved spot A", x:150, y:90, radius:3}],
    },
  };
  element("advanced").placeholder = JSON.stringify(examples[operation()] || {});
  const others = state.captures.filter(item => item.id !== state.current?.id);
  const extra = element("other-captures");
  if (tool.maximum === 2) {
    const choice = make("select");
    choice.id = "secondary";
    choice.append(option("","Choose a capture"), ...others.map(x => option(x.id,x.measurement.name)));
    const label = make("label","Second capture");
    label.append(choice);
    extra.replaceChildren(label);
  } else if (tool.maximum > 2) {
    const listing = make("div", undefined, "check-list");
    for (const item of others) {
      const label = make("label", item.measurement.name, "check");
      const check = make("input");
      check.value = item.id;
      check.type = "checkbox";
      check.className = "timed-choice";
      label.prepend(check);
      listing.append(label);
    }
    extra.replaceChildren(make("p","Additional captures"), listing);
  } else {
    extra.replaceChildren();
  }
  element("preview").disabled = !state.current;
  element("save").disabled = !state.current;
  element("analysis-result").hidden = true;
  const isRegistration = operation() === "registration";
  element("registration-choices").hidden = !isRegistration;
  element("spot-check-tools").hidden = !isRegistration;
  state.lastRegistration = null;
  element("primary-shift").replaceChildren();
  element("registration-choice-note").textContent = "";
}
function inputForMeasurement(save) {
  const selected = state.current;
  const tool = op();
  if (!selected) throw new Error("Choose a capture first.");
  const captures = [selected.id];
  if (tool.maximum === 2 && element("secondary")?.value) captures.push(element("secondary").value);
  if (tool.maximum > 2) captures.push(...Array.from(document.querySelectorAll(".timed-choice:checked")).map(item => item.value));
  if (captures.length < tool.minimum) throw new Error("Select at least " + tool.minimum + " captures.");
  const params = {};
  for (const input of document.querySelectorAll("[data-parameter]")) {
    if (!input.value) continue;
    if (input.dataset.parameter === "shift_steps") {
      const steps = input.value.split(",").map(item => Number(item.trim())).filter(item => Number.isInteger(item));
      // Only an explicit non-empty list engages discrete mode; blank keeps the legacy shift fields.
      if (steps.length) params.shift_steps = steps;
    } else {
      params[input.dataset.parameter] = input.type === "number" ? Number(input.value) : input.value;
    }
  }
  const custom = element("advanced").value.trim();
  if (custom || ["mosaic","material","registration"].includes(operation())) {
    const advanced = JSON.parse(custom || element("advanced").placeholder);
    if (!advanced || typeof advanced !== "object" || Array.isArray(advanced)) throw new Error("Advanced parameters must be a JSON object.");
    Object.assign(params, advanced);
  }
  if (state.points.length) {
    if (tool.drawing === "pair" && state.points.length !== 2) throw new Error("Mark two locations on the image.");
    if (tool.drawing === "line" && state.points.length < 2) throw new Error("Mark at least two profile points.");
    if (tool.drawing === "polygon" && state.points.length < 3) throw new Error("Mark at least three polygon vertices.");
    if (tool.drawing === "pair") params.markers = state.points;
    else if (tool.drawing !== "none") params.points = state.points;
  } else if (operation() === "registration" && params.shift_steps) {
    throw new Error("Circle the wall section to check before running the discrete registration.");
  }
  const chosenPrimary = element("primary-shift");
  if (operation() === "registration" && chosenPrimary && chosenPrimary.value !== "") {
    params.primary_shift = Number(chosenPrimary.value);
  }
  return { operation:operation(), captures, params, save };
}
function metrics(target, statistics) {
  const stats = make("div",undefined,"metrics");
  for (const [name,value] of Object.entries(statistics || {})) {
    const metric = make("div", undefined, "metric");
    metric.append(make("strong",valueLabel(value)), make("small",itemLabel(name)));
    stats.append(metric);
  }
  target.replaceChildren(stats);
}
function profileChart(item) {
  const values = item.surface_c;
  if (!Array.isArray(values)) return null;
  const finite = values.filter(x => x !== null);
  if (!finite.length) return null;
  const canvas = make("canvas",undefined,"profile-chart");
  canvas.width = 360;
  canvas.height = 120;
  const draw = canvas.getContext("2d");
  const min = Math.min(...finite), max = Math.max(...finite);
  draw.strokeStyle = "#a9e5ae";
  draw.lineWidth = 1.7;
  draw.beginPath();
  let pen = false;
  for (const [index,value] of values.entries()) {
    if (value === null) {pen = false; continue;}
    const x = 8 + index / Math.max(1, values.length - 1) * 344;
    const y = 109 - (value - min) / Math.max(0.01,max - min) * 98;
    if (!pen) draw.moveTo(x,y);
    else draw.lineTo(x,y);
    pen = true;
  }
  draw.stroke();
  return canvas;
}
function reportData(target, report) {
  const result = [];
  if (report.legend) result.push(make("p",report.legend));
  if (report.decision?.reason) result.push(make("p",report.decision.reason));
  const retake = retakeSummary(report.retake_conclusions);
  if (retake) result.push(retake);
  if (report.profile) {
    const profile = profileChart(report.profile);
    if (profile) result.push(profile);
  }
  for (const [key, rows] of Object.entries(report)) {
    if (key === "captures" || !Array.isArray(rows) || !rows.length || Array.isArray(rows[0]) || typeof rows[0] !== "object") continue;
    const detail = make("details",undefined,"data-block");
    const summary = make("summary",itemLabel(key) + " · " + rows.length);
    const content = make("div",undefined,"table-scroll");
    const table = make("table");
    const header = make("tr");
    const cols = Object.keys(rows[0]);
    header.append(...cols.map(name => make("th",itemLabel(name))));
    table.append(header);
    for (const row of rows.slice(0, 120)) {
      const tr = make("tr");
      tr.append(...cols.map(name => make("td",valueLabel(row[name]))));
      table.append(tr);
    }
    content.append(table);
    detail.append(summary,content);
    result.push(detail);
  }
  target.replaceChildren(...result);
}
async function measure(save) {
  const body = inputForMeasurement(save);
  notice(save ? "Saving finding…" : "Measuring…");
  element("save").disabled = element("preview").disabled = true;
  try {
    const response = await fetchJSON(surveyURL("measure"), json(body));
    const report = response.report;
    element("analysis-result").hidden = false;
    element("analysis-title").textContent = report.title;
    metrics(element("analysis-stats"), report.statistics);
    if (body.operation === "registration" && report.shift_options) {
      presentRegistrationChoices(report);
    } else {
      element("registration-choices").hidden = true;
      element("spot-check-tools").hidden = operation() !== "registration";
    }
    reportData(element("analysis-details"), report);
    notice(save ? "Finding saved." : "Measurement complete.");
    if (save) {
      await listFindings();
      await showFinding(response.id);
      showTab("results");
    }
  } finally {
    element("save").disabled = element("preview").disabled = !state.current;
  }
}
function presentRegistrationChoices(report) {
  state.lastRegistration = report;
  const picker = element("primary-shift");
  const current = picker.value === "" ? String(report.statistics.primary_shift_px) : picker.value;
  picker.replaceChildren(...report.shift_options.map(item => {
    const text = item.shift_x + " px · fit " + item.marker_rms_px + " px RMS · wall " +
      Math.round(item.coverage * 100) + "%";
    const choice = option(String(item.shift_x), text);
    choice.title = item.tradeoff;
    return choice;
  }));
  if ([...picker.options].some(item => item.value === current)) picker.value = current;
  element("registration-choices").hidden = false;
  const bestFit = report.statistics.best_marker_rms_px;
  const bestCover = Math.round(report.statistics.best_coverage * 100);
  element("registration-choice-note").textContent =
    "All retained shifts still satisfy marker pairing and wall coverage. " +
    "Tighter alignment loses wall samples and fuller wall coverage loses fit precision; each option lists what it gives up. Best fit " +
    bestFit + " px RMS, best coverage " + bestCover + "%.";
}
function retakeSummary(conclusions) {
  if (!Array.isArray(conclusions) || !conclusions.length) return null;
  const block = make("div", undefined, "retake-block");
  block.append(make("h3", "Re-shoot spot conclusions"));
  for (const item of conclusions) {
    const card = make("div", undefined, "retake-item " + (item.conclusion === "undetermined" ? "undetermined" : "settled"));
    const heading = make("strong", item.label + " · " + item.conclusion.replaceAll("_", " "));
    card.append(heading, make("p", item.reason));
    if (item.readings?.length) {
      const rows = item.readings.map(reading => make("small",
        reading.shift_x + " px → " + (reading.sample_pixels ? reading.second_median_c + " °C (Δ " + reading.difference_c + " °C, " + reading.verdict + ")" : "missing sample")));
      card.append(...rows);
    }
    block.append(card);
  }
  return block;
}
function showTab(key) {
  state.tab = key;
  for (const tab of tabs) {
    element(tab + "-panel").hidden = tab !== key;
    if (tab === key) element(tab + "-tab").setAttribute("aria-current", "page");
    else element(tab + "-tab").removeAttribute("aria-current");
  }
}
async function listFindings() {
  if (!state.survey) return;
  const data = await fetchJSON(surveyURL("results"));
  state.results = data.results;
  element("result-count").textContent = data.results.length || "";
  paintFindings();
}
function paintFindings() {
  const choices = state.results.map(item => {
    const button = make("button",item.title + (item.review ? " · " + item.review.status : ""));
    button.setAttribute("aria-pressed", String(item.id === state.active?.id));
    button.addEventListener("click", () => showFinding(item.id).catch(err));
    return button;
  });
  element("saved-list").replaceChildren(...choices.length ? choices : [make("p","No findings have been saved.")]);
  element("exchange-items").replaceChildren(...state.results.map(item => {
    const label = make("label",item.title,"check");
    const checkbox = make("input");
    checkbox.type = "checkbox";
    checkbox.value = item.id;
    label.prepend(checkbox);
    return label;
  }));
}
async function showFinding(id) {
  const [data, layers] = await Promise.all([fetchJSON(resURL(id)),fetchJSON(resURL(id,"layers"))]);
  state.active = data;
  element("saved-detail").hidden = false;
  element("saved-title").textContent = data.report.title;
  element("saved-info").textContent = longDate(data.created_at) + " · " + data.report.unit + " · " + data.report.captures.map(cap => cap.name).join(", ");
  element("result-layer").replaceChildren(option("none","Measurements only"), ...layers.layers.map(layer => option(layer,itemLabel(layer))));
  if (layers.layers.includes(data.report.default_layer)) element("result-layer").value = data.report.default_layer;
  element("table-choice").replaceChildren(...data.tables.map(table => option(table,itemLabel(table))));
  element("eligible").textContent = data.review.eligibility.reason;
  element("verify-result").disabled = !data.review.eligibility.eligible;
  element("status-history").replaceChildren(...data.review.history.map(row => make("p",row.status + " · " + row.reviewer + " · " + longDate(row.recorded_at) + (row.note ? " · " + row.note : ""))));
  metrics(element("saved-stats"), data.report.statistics);
  reportData(element("saved-data"), data.report);
  updateEvidenceLinks();
  paintFindings();
}
function updateEvidenceLinks() {
  const id = state.active?.id;
  if (!id) return;
  const layer = element("result-layer").value;
  const selected = {layer};
  element("saved-image").src = resURL(id,"view.png") + "?" + settings(selected);
  element("download-plate").href = resURL(id,"plate.png") + "?" + settings(selected);
  element("download-grid").href = resURL(id,"grid.csv");
  element("download-table").href = resURL(id,"table.csv") + "?" + settings({name:element("table-choice").value});
}
async function review(status) {
  const data = state.active;
  if (!data) return;
  const payload = {
    status, revision:data.review.decision?.revision || 0, reviewer:element("reviewer").value,
    note:element("review-note").value,
  };
  await fetchJSON(resURL(data.id,"review"),json(payload));
  await listFindings();
  await showFinding(data.id);
  notice("Inspection decision saved.");
}
async function saveBundle() {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("exchange"), json({results:ids,include_captures:element("with-original").checked}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"thermodesk-evidence.zip");
}
async function saveDownload(response, name) {
  const anchor = make("a");
  const href = URL.createObjectURL(await response.blob());
  anchor.href = href;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href),3000);
}
const on = (id,event,handler) => element(id).addEventListener(event,handler);
const click = (id,action) => on(id,"click",() => Promise.resolve().then(action).catch(err));
const submit = (id,action) => on(id,"submit",ev => {ev.preventDefault(); Promise.resolve().then(action).catch(err);});
on("overlay","pointermove",ev => {
  const point = pointer(ev);
  if (point) element("cursor-position").textContent = "x " + point[0] + " · y " + point[1];
});
on("overlay","click",ev => pick(ev).catch(err));
on("capture-image","load",drawOverlay);
on("operation","change",() => {resetMarks(); updateFields();});
on("survey-select","change",ev => {if (ev.target.value) loadSurvey(ev.target.value).catch(err);});
on("view-style","change",() => paintView().catch(err));
on("palette","change",() => paintView().catch(err));
on("result-layer","change",updateEvidenceLinks);
on("table-choice","change",updateEvidenceLinks);
on("primary-shift","change",() => {
  const report = state.lastRegistration;
  if (!report) return;
  const wanted = Number(element("primary-shift").value);
  if (wanted === report.statistics.primary_shift_px) return;
  measure(false).catch(err);
});
click("use-saved-spots",() => {
  if (!state.spots.length) throw new Error("Save at least one spot reading on the first capture first.");
  const box = element("advanced");
  let advanced = {};
  if (box.value.trim()) {
    advanced = JSON.parse(box.value);
    if (!advanced || typeof advanced !== "object" || Array.isArray(advanced)) throw new Error("Advanced parameters must be a JSON object.");
  }
  advanced.check_points = state.spots.map(spot => ({
    title: spot.title,
    x: spot.x,
    y: spot.y,
    radius: spot.observed.aperture_radius,
  }));
  box.value = JSON.stringify(advanced, null, 2);
  notice("Saved spots and their reading radii are now the re-shoot check points.");
});
click("clear-marks",resetMarks);
click("open-demo",async () => {
  notice("Opening training survey…");
  const survey = await fetchJSON("/api/workspaces/demo",json({}));
  await listSurveys();
  await loadSurvey(survey.id);
  notice("Training survey ready.");
});
click("new-survey",() => element("survey-dialog").showModal());
click("upload-capture",() => element("upload-dialog").showModal());
click("save-spot",() => element("spot-dialog").showModal());
for (const key of tabs) click(key + "-tab",() => showTab(key));
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click",() => element(button.dataset.close).close());
click("preview",() => measure(false));
click("save",() => measure(true));
click("retake-result",() => review("retake"));
click("reproduce-result",async () => {
  if (!state.active) return;
  const data = await fetchJSON(resURL(state.active.id,"reproduce"),json({}));
  notice(data.match ? "The rerun matches the saved report and all measurement planes." : "One or more saved measurements differ from a rerun.", !data.match);
});
click("export-exchange",saveBundle);
click("export-field-sheet",async () => {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("field-sheet.pdf"),json({results:ids}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"thermodesk-field-sheet.pdf");
});
submit("batch-form",async () => {
  if (!state.survey) throw new Error("Open the target survey first.");
  const form = element("batch-form");
  const data = await fetchJSON(surveyURL("intake/preview"),{method:"POST",body:new FormData(form)});
  state.batch = {survey:state.survey.id, file:form.elements.bundle.files[0], checksum:data.checksum};
  element("batch-verification").replaceChildren(
    make("p",data.title + " · " + data.count + " capture(s)"),
    ...data.captures.map(item => make("p",item.name + " · " + item.measured_pixels + " measured pixels"))
  );
  element("batch-commit").disabled = false;
});
click("batch-commit",async () => {
  const form = element("batch-form");
  const batch = state.batch;
  if (!state.survey || !batch || batch.survey !== state.survey.id || batch.file !== form.elements.bundle.files[0]) {
    throw new Error("Preview the selected capture archive in this survey first.");
  }
  const body = new FormData(form);
  body.set("checksum",batch.checksum);
  const data = await fetchJSON(surveyURL("intake/commit"),{method:"POST",body});
  await loadSurvey(state.survey.id);
  element("batch-commit").disabled = true;
  notice(data.previously_imported ? "This capture archive was previously imported." : "Capture archive imported.");
});
submit("survey-form",async () => {
  const form = element("survey-form");
  const survey = await fetchJSON("/api/workspaces",json(Object.fromEntries(new FormData(form))));
  element("survey-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(survey.id);
});
submit("upload-form",async () => {
  if (!state.survey) return;
  const form = element("upload-form");
  const item = await fetchJSON(surveyURL("captures"),{method:"POST",body:new FormData(form)});
  element("upload-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(state.survey.id,item.id);
  notice("Capture saved.");
});
submit("spot-form",async () => {
  if (!state.current || !state.pixel) return;
  const form = element("spot-form");
  const body = Object.fromEntries(new FormData(form));
  [body.x,body.y] = state.pixel;
  await fetchJSON(capURL(state.current.id,"spots"),json(body));
  element("spot-dialog").close();
  form.reset();
  await listSpots();
});
submit("review-form",() => review("verified"));
submit("check-exchange",async () => {
  const form = element("check-exchange");
  const response = await fetchJSON("/api/exchange/verify",{method:"POST",body:new FormData(form)});
  element("restore-exchange").hidden = !response.originals.every(item => item.original_included);
  element("exchange-verification").replaceChildren(
    make("p",response.survey + " · " + response.results.length + " findings · all declared checksums verified."),
    ...response.originals.map(item => make("p",item.name + " · " + (item.original_included ? "Original plane checked" : "Reference only")))
  );
});
click("restore-exchange",async () => {
  const form = element("check-exchange");
  const data = await fetchJSON("/api/exchange/restore",{method:"POST",body:new FormData(form)});
  await listSurveys();
  await loadSurvey(data.survey.id);
  notice("Restored " + data.results + " findings for independent review.");
});
async function boot() {
  const toolData = await fetchJSON("/api/tools");
  setTools(toolData.tools);
  updateFields();
  await listSurveys();
  let recent = null;
  try { recent = JSON.parse(localStorage.getItem("thermodesk-last")); } catch {}
  if (recent?.survey && state.workspaces.some(item => item.id === recent.survey)) await loadSurvey(recent.survey,recent.capture);
}
boot().catch(err);
