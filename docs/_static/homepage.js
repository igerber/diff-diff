/* The interactive chart at the top of the documentation homepage.
 *
 * Loaded only on index.html (docs/conf.py). The markup is in
 * docs/_homepage/chart.html. That file also holds a static copy of what this
 * script draws first, for visitors without JavaScript. After a change to the
 * defaults, the texts or the drawing, regenerate the static copy:
 *   npm ci --prefix .github/scripts --ignore-scripts
 *   node .github/scripts/homepage_chart.mjs --write
 *
 * The model: two groups, 12 weeks, launch after week 6. Both groups share a
 * common trend. Noise aside,
 *   before/after on the treated group = effect + common trend + drift
 *   DiD                               = effect + drift
 * The estimates are computed from the 24 points that are drawn, so the noise
 * moves them too. Each drift shape adds exactly `drift` to both estimates.
 */
(() => {
  "use strict";
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => document.querySelectorAll(selector);
  const svg = $("#dd-chart");
  if (!svg) return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const WEEKS = 12;
  const PRE = 6; // weeks before the launch
  const COMMON = 3.6; // common trend, as the change from the average before to after
  const SEED = 534; // fixed, so that every visitor first sees the same picture
  const START = { effect: 5, noise: 0.5, drift: 0, when: "after" };
  const SLIDERS = ["effect", "noise", "drift"];
  const DEMO_DRIFT = 2.5;
  const state = { ...START };

  // ---- Model ----------------------------------------------------------------
  // Seeded uniform draws (mulberry32), turned into normal draws (Box-Muller).
  let seed = SEED;
  const uniform = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () =>
    Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  const noiseTreated = Array.from({ length: WEEKS }, normal);
  const noiseControl = Array.from({ length: WEEKS }, normal);
  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

  function model() {
    const treated = [];
    const control = [];
    for (let i = 0; i < WEEKS; i++) {
      const post = i >= PRE;
      const trend = (COMMON / PRE) * i;
      let drift = 0;
      if (state.when === "both") drift = (state.drift / PRE) * i;
      else if (post) drift = (state.drift * (i - PRE + 1)) / 3.5; // 3.5 = mean of 1..6
      treated.push(10 + trend + (post ? state.effect : 0) + drift + state.noise * noiseTreated[i]);
      control.push(4 + trend + state.noise * noiseControl[i]);
    }
    const treatedBefore = mean(treated.slice(0, PRE));
    const controlBefore = mean(control.slice(0, PRE));
    const beforeAfter = mean(treated.slice(PRE)) - treatedBefore;
    const did = beforeAfter - (mean(control.slice(PRE)) - controlBefore);
    // DiD's estimate without the launch: the control group's path, moved to the treated level.
    const estimated = control.slice(PRE).map((v) => v + treatedBefore - controlBefore);
    return { treated, control, estimated, beforeAfter, did };
  }

  // ---- Drawing --------------------------------------------------------------
  let m;
  let hover = null;
  let X;
  let Y;

  const fmt = (v, digits = 1) => {
    const text = v.toFixed(digits);
    return (Number(text) === 0 ? text.replace("-", "") : text).replace("-", "\u2212");
  };
  const signed = (v) => (Number(v.toFixed(1)) > 0 ? "+" : "") + fmt(v);
  const px = (v) => String(Math.round(v * 10) / 10);

  function add(name, attributes, text) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, typeof value === "number" ? px(value) : value);
    }
    if (text !== undefined) node.textContent = text;
    return svg.appendChild(node);
  }

  function draw() {
    m = model();
    const width = svg.clientWidth;
    const height = svg.clientHeight;
    if (!width) return;
    const small = width < 480;
    const top = small ? 34 : 36;
    const bottom = 40;
    const all = [...m.treated, ...m.control, ...m.estimated];
    const low = Math.min(2, Math.min(...all) - 1.6);
    let high = Math.max(24, Math.max(...all) + 1.2);
    // On wide screens the title and the install line lie over the weeks before
    // the launch. Stretch the axis so that the lines stay below them.
    const covered =
      $(".dd-intro").getBoundingClientRect().bottom - svg.getBoundingClientRect().top;
    if (covered > 0) {
      const free = Math.max(height - bottom - covered - 44, 60);
      const highest = Math.max(...m.treated.slice(0, PRE));
      high = Math.max(high, low + ((highest - low) * (height - top - bottom)) / free);
    }
    const step = width / WEEKS;
    X = (i) => step * (i + 0.5);
    Y = (v) => top + ((high - v) / (high - low)) * (height - top - bottom);
    const points = (values, offset = 0) =>
      values.map((v, i) => `${px(X(i + offset))} ${px(Y(v))}`);
    const line = (values, offset) => "M" + points(values, offset).join("L");

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();
    const launch = step * PRE;
    add("rect", { class: "dd-after", x: launch, y: 0, width: width - launch, height });
    for (let i = 0; i < WEEKS; i++) {
      if (small && i % 2) continue;
      const unit = i ? "" : small ? "Wk " : "Week ";
      const at = { class: "dd-tick", x: X(i), y: height - 14, "text-anchor": "middle" };
      add("text", at, unit + (i + 1));
    }
    const post = m.treated.slice(PRE);
    const back = points(m.estimated, PRE).reverse().join("L");
    add("path", { class: "dd-area", d: `${line(post, PRE)}L${back}Z` });
    add("line", { class: "dd-launch", x1: launch, x2: launch, y1: 0, y2: height });
    add("text", { class: "dd-label", x: launch + 9, y: 26 }, "Launch");
    add("path", { class: "dd-estimated", d: line(m.estimated, PRE) });
    add("path", { class: "dd-control", d: line(m.control) });
    add("path", { class: "dd-treated", d: line(m.treated) });
    m.control.forEach((v, i) =>
      add("rect", { class: "dd-control-mark", x: X(i) - 4, y: Y(v) - 4, width: 8, height: 8 })
    );
    m.treated.forEach((v, i) => add("circle", { class: "dd-treated-mark", cx: X(i), cy: Y(v), r: 5 }));
    drawLabels(step, launch);
    if (hover !== null) {
      add("line", { class: "dd-cross", x1: X(hover), x2: X(hover), y1: top - 6, y2: height - bottom });
    }
  }

  // Each label sits next to its own line, where no other line crosses it.
  function drawLabels(step, launch) {
    const heightAt = (values, offset, x) => {
      const q = Math.max(0, Math.min(values.length - 1, (x - X(offset)) / step));
      const i = Math.floor(q);
      const j = Math.min(i + 1, values.length - 1);
      return Y(values[i] + (values[j] - values[i]) * (q - i));
    };
    const along = (values, offset, x, width) => {
      const ys = [];
      for (let p = x - 3; p <= x + width + 3; p += 4) ys.push(heightAt(values, offset, p));
      return ys;
    };
    const label = (text) => add("text", { class: "dd-label", x: 0, y: 0 }, text);
    const place = (node, x, y) => {
      node.setAttribute("x", px(x));
      node.setAttribute("y", px(y));
    };

    const left = Math.max(8, X(0) - 6);
    const treated = label("Treated group");
    const treatedWidth = treated.getComputedTextLength();
    place(treated, left, Math.min(...along(m.treated, 0, left, treatedWidth)) - 14);
    const control = label("Control group");
    const controlWidth = control.getComputedTextLength();
    place(control, left, Math.max(...along(m.control, 0, left, controlWidth)) + 24);

    let best = null;
    for (const text of ["DiD's estimate without the launch", "Estimated path"]) {
      const node = label(text);
      const width = node.getComputedTextLength();
      node.remove();
      for (const below of [true, false]) {
        for (let x = X(WEEKS - 1) + 5 - width; x >= launch + 8; x -= 10) {
          const own = along(m.estimated, PRE, x, width);
          const y = below ? Math.max(...own) + 19 : Math.min(...own) - 9;
          const others = [
            ...along(m.control.slice(PRE), PRE, x, width),
            ...along(m.treated.slice(PRE), PRE, x, width),
          ];
          const gaps = others.map((v) => (v < y - 5 ? y - 12 - v : v - y - 4));
          const room = Math.min(8, ...gaps);
          if (!best || room > best.room + 0.5) best = { room, text, x, y };
        }
      }
      if (best && best.room >= 6) break;
    }
    if (best) place(label(best.text), best.x, best.y);
  }

  // ---- Text -----------------------------------------------------------------
  // The URLs come from the diagnostics table further down the page.
  function link(name, text) {
    const target = $(`.bd-article a[href*="diff_diff.${name}.html"]`);
    return target ? `<a href="${target.getAttribute("href")}">${text}</a>` : text;
  }

  function explanation() {
    const naive = m.beforeAfter - state.effect;
    const did = m.did - state.effect;
    if (state.drift === 0) {
      const start =
        `Before/after is off by <b>${signed(naive)}</b>. It counts the growth that both ` +
        "groups share as if the launch had caused it. DiD subtracts that growth";
      return Math.abs(did) < 0.75
        ? `${start} and lands within ${fmt(Math.max(Math.abs(did), 0.1))} of the true effect.`
        : `${start}. It is still off by <b>${signed(did)}</b> here, and all of that is noise.`;
    }
    const lucky = Math.abs(did) < 0.3 ? ", close only because noise and drift happen to cancel" : "";
    const start = `Now the trends drift apart, and DiD is off by <b>${signed(did)}</b>${lucky}. `;
    return state.when === "after"
      ? start +
          "The drift starts after the launch, so no check of the earlier weeks can reveal it. " +
          `${link("HonestDiD", "Honest DiD")} does not remove this error. It shows how your ` +
          "conclusion holds up if the trends differ by a given amount."
      : start +
          "The drift is there before the launch too, so a pre-trend check may catch it. " +
          "Finding nothing is not proof that the trends are parallel. " +
          `${link("PreTrendsPower", "Pre-trends power")} shows how large a drift the check could miss.`;
  }

  // ---- Controls -------------------------------------------------------------
  const tip = $("#dd-tip");
  let announce;
  function update() {
    draw();
    if (hover !== null) showTip();
    for (const key of SLIDERS) {
      const input = $(`#dd-${key}`);
      const digits = key === "noise" ? 2 : 1; // the noise moves in quarter steps
      const text = key === "drift" ? signed(state[key]) : fmt(state[key], digits);
      input.value = state[key];
      input.setAttribute("aria-valuetext", text);
      const share = (state[key] - input.min) / (input.max - input.min);
      input.style.setProperty("--dd-share", `${share * 100}%`);
      $(`#dd-${key}-value`).textContent = text;
    }
    $$("[name=dd-when]").forEach((radio) => (radio.checked = radio.value === state.when));
    const numbers = { effect: state.effect, naive: m.beforeAfter, did: m.did };
    for (const [key, value] of Object.entries(numbers)) {
      $(`[data-dd="${key}"]`).textContent = fmt(value);
    }
    $("#dd-explanation").innerHTML = explanation();
    $("#dd-points").innerHTML = m.treated
      .map((v, i) => {
        const cells = [i + 1, i < PRE ? "before" : "after", fmt(v, 2), fmt(m.control[i], 2)];
        return `<tr>${cells.map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
      })
      .join("\n");
    const changed = Object.keys(START).some((key) => state[key] !== START[key]);
    $("#dd-next").textContent = state.drift === 0 ? "Let the trends drift apart" : "Start over";
    $("#dd-reset").hidden = !(changed && state.drift === 0);
    // Screen readers hear the result once the visitor stops moving a slider.
    clearTimeout(announce);
    announce = setTimeout(() => {
      $("#dd-live").textContent =
        `True effect ${fmt(state.effect)}. Before/after ${fmt(m.beforeAfter)}. DiD ${fmt(m.did)}.`;
    }, 500);
  }

  for (const key of SLIDERS) {
    $(`#dd-${key}`).addEventListener("input", (event) => {
      state[key] = Number(event.target.value);
      update();
    });
  }
  $$("[name=dd-when]").forEach((radio) =>
    radio.addEventListener("change", () => {
      state.when = radio.value;
      if (state.drift === 0) state.drift = DEMO_DRIFT; // otherwise nothing would change
      update();
    })
  );
  $("#dd-next").addEventListener("click", () => {
    if (state.drift === 0) state.drift = DEMO_DRIFT;
    else Object.assign(state, START);
    update();
  });
  $("#dd-reset").addEventListener("click", () => {
    Object.assign(state, START);
    update();
    $("#dd-next").focus();
  });

  // ---- Values under the pointer -----------------------------------------------
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const step = X(1) - X(0);
    const week = Math.round((event.clientX - box.left - X(0)) / step);
    const i = Math.max(0, Math.min(WEEKS - 1, week));
    if (i !== hover) {
      hover = i;
      draw();
    }
    showTip();
  });
  function showTip() {
    const i = hover;
    tip.innerHTML =
      `<b>Week ${i + 1}</b><br>Treated ${fmt(m.treated[i])}<br>Control ${fmt(m.control[i])}`;
    tip.hidden = false;
    const width = tip.offsetWidth;
    const side = X(i) + width + 20 > svg.clientWidth ? -width - 12 : 12;
    tip.style.left = `${Math.max(4, X(i) + side)}px`;
    tip.style.top = `${Math.max(4, Y(m.treated[i]) - 70)}px`;
  }
  svg.addEventListener("pointerleave", () => {
    hover = null;
    tip.hidden = true;
    draw();
  });

  update();
  new ResizeObserver(draw).observe(svg);
  new ResizeObserver(draw).observe($(".dd-intro"));
  // Without this mark, chart.html brings the static chart back.
  document.documentElement.classList.add("dd-live");
})();
