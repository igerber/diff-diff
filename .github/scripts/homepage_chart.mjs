/* The documentation homepage's chart: writes its static copy and checks it.
 *
 * docs/_static/homepage.js draws the chart in the browser. For visitors
 * without JavaScript, docs/_homepage/chart.html holds a static copy of the
 * first picture, its numbers, its explanation and its table of points. This
 * script runs homepage.js in jsdom, which needs no docs build.
 *
 *   npm ci --prefix .github/scripts --ignore-scripts
 *   node .github/scripts/homepage_chart.mjs            check (fails on a stale copy)
 *   node .github/scripts/homepage_chart.mjs --write    regenerate the static copy
 *   node .github/scripts/homepage_chart.mjs --built    also check docs/_build/html
 *   node .github/scripts/homepage_chart.mjs --cases    print model cases as JSON
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { JSDOM } from "jsdom";

const FRAGMENT = "docs/_homepage/chart.html";
const SCRIPT = readFileSync("docs/_static/homepage.js", "utf8");
const BUILT = "docs/_build/html";
const COMMON_TREND = 3.6; // COMMON in homepage.js

// The size of the chart, and how far the title block reaches down over it, as
// measured in a browser window of 1440x900 and 390x900. jsdom has no layout.
const WIDE = { width: 1440, height: 531, covered: 267.5 };
const NARROW = { width: 390, height: 350, covered: 0 };

let failures = 0;
const check = (label, ok, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}: ${label}${ok || !detail ? "" : ` - ${detail}`}`);
  if (!ok) failures += 1;
};

// Stands in for the parts of docs/index.rst that homepage.js reads.
const page = (fragment, links) => `<!DOCTYPE html><html><body><article class="bd-article">
<div class="dd-intro"></div>
${fragment}
${links ? '<a href="api/diff_diff.HonestDiD.html">H</a><a href="api/diff_diff.PreTrendsPower.html">P</a>' : ""}
</article></body></html>`;

function open(fragment, size, { links = true } = {}) {
  const dom = new JSDOM(page(fragment, links), { runScripts: "outside-only" });
  const { window } = dom;
  const { document } = window;
  window.ResizeObserver = class {
    observe() {}
  };
  // About the width of Archivo at the label's 15.5px.
  window.SVGElement.prototype.getComputedTextLength = function () {
    return this.textContent.length * 7.9;
  };
  const svg = document.querySelector("#dd-chart");
  Object.defineProperty(svg, "clientWidth", { value: size.width });
  Object.defineProperty(svg, "clientHeight", { value: size.height });
  document.querySelector(".dd-intro").getBoundingClientRect = () => ({ bottom: size.covered });
  svg.getBoundingClientRect = () => ({ top: 0, left: 0, width: size.width });
  window.eval(SCRIPT);

  const $ = (selector) => document.querySelector(selector);
  return {
    window,
    $,
    number: (key) => Number($(`[data-dd="${key}"]`).textContent.replace("\u2212", "-")),
    slide(key, value) {
      $(`#dd-${key}`).value = value;
      $(`#dd-${key}`).dispatchEvent(new window.Event("input"));
    },
    start(when) {
      const radio = $(`[name=dd-when][value=${when}]`);
      radio.checked = true;
      radio.dispatchEvent(new window.Event("change"));
    },
    points: () =>
      [...document.querySelectorAll("#dd-points tr")].map((row) =>
        [...row.cells].slice(2).map((cell) => Number(cell.textContent.replace("\u2212", "-")))
      ),
  };
}

const source = readFileSync(FRAGMENT, "utf8");

// --- The static copy -------------------------------------------------------
function withStaticCopy(fragment) {
  const replace = (text, pattern, value) => {
    if (!pattern.test(text)) throw new Error(`${FRAGMENT}: ${pattern} not found`);
    return text.replace(pattern, (_, before, after) => before + value + after);
  };
  const chart = (size, name) => {
    const svg = open(fragment, size).$("#dd-chart").cloneNode(true);
    svg.removeAttribute("id");
    svg.setAttribute("class", `dd-${name}`);
    return svg.outerHTML.replaceAll("><", ">\n<");
  };
  const first = open(fragment, WIDE);
  let text = fragment;
  for (const [name, size] of [["wide", WIDE], ["narrow", NARROW]]) {
    const block = new RegExp(`(<!-- static:${name} -->)[^]*?(<!-- /static:${name} -->)`);
    text = replace(text, block, `\n${chart(size, name)}\n`);
  }
  for (const key of ["effect", "naive", "did"]) {
    const number = first.$(`[data-dd="${key}"]`).textContent;
    text = replace(text, new RegExp(`(<b data-dd="${key}">)[^<]*(</b>)`), number);
  }
  const explanation = first.$("#dd-explanation").innerHTML;
  text = replace(text, /(<p id="dd-explanation">)[^]*?(<\/p>)/, explanation);
  const rows = first.$("#dd-points").innerHTML;
  return replace(text, /(<tbody id="dd-points">)[^]*?(<\/tbody>)/, `\n${rows}\n`);
}

const mode = process.argv[2] ?? "";
if (!["", "--write", "--built", "--cases"].includes(mode)) {
  console.error(`Unknown option ${mode}`);
  process.exit(2);
}
if (mode === "--write") {
  writeFileSync(FRAGMENT, withStaticCopy(source));
  console.log(`Wrote the static chart to ${FRAGMENT}`);
  process.exit(0);
}
if (mode === "--cases") {
  const view = open(source, WIDE);
  const cases = [];
  for (const effect of [0, 3, 5, 8])
    for (const noise of [0, 0.5, 2])
      for (const drift of [-3, 1, 2.5])
        for (const when of ["after", "both"]) {
          view.slide("effect", effect);
          view.slide("noise", noise);
          view.slide("drift", drift);
          view.start(when);
          cases.push({ effect, noise, drift, when, points: view.points(), naive: view.number("naive"), did: view.number("did") });
        }
  console.log(JSON.stringify(cases));
  process.exit(0);
}

check(
  "the static chart is what homepage.js draws",
  withStaticCopy(source) === source,
  "run: node .github/scripts/homepage_chart.mjs --write"
);

{
  const css = readFileSync("docs/_static/homepage.css", "utf8");
  const marks = open(source, WIDE).window.document.querySelectorAll("#dd-chart [class]");
  const unstyled = [...new Set([...marks].map((mark) => mark.getAttribute("class")))]
    .flatMap((names) => names.split(" "))
    .filter((name) => !new RegExp(`\\.${name}\\b(?!-)`).test(css));
  check("every mark in the chart has a style", !unstyled.length, unstyled.join(" "));
}

// --- The model and the controls --------------------------------------------
const near = (a, b) => Math.abs(a - b) < 0.051; // the page shows one decimal
{
  const view = open(source, WIDE);
  const before = ["effect", "naive", "did"].map(view.number);
  view.slide("noise", 0);
  const wrong = [];
  for (const effect of [0, 5, 8])
    for (const drift of [-3, 0, 2.5])
      for (const when of ["after", "both"]) {
        view.start(when); // may set a drift, so the slider comes last
        view.slide("effect", effect);
        view.slide("drift", drift);
        const ok =
          near(view.number("effect"), effect) &&
          near(view.number("did"), effect + drift) &&
          near(view.number("naive"), effect + drift + COMMON_TREND);
        if (!ok) wrong.push([effect, drift, when].join("/"));
      }
  check("without noise, DiD and before/after follow the model", !wrong.length, wrong.join(" "));

  view.slide("drift", 2.5);
  view.$("#dd-next").click();
  const after = ["effect", "naive", "did"].map(view.number);
  check("'Start over' restores the first numbers", String(after) === String(before), `${after}`);
  view.$("#dd-next").click();
  check("the button lets the trends drift apart", near(view.number("did"), before[2] + 2.5));
  view.slide("drift", 0);
  check("'Start over' stays away when nothing changed", view.$("#dd-reset").hidden);
  view.slide("effect", 2);
  check("a changed effect brings 'Start over'", !view.$("#dd-reset").hidden);
  view.$("#dd-reset").click();
  check("'Start over' resets the effect", view.number("effect") === 5);

  const hrefs = [];
  for (const when of ["after", "both"]) {
    view.start(when);
    hrefs.push(view.$("#dd-explanation a")?.getAttribute("href"));
  }
  const expected = ["api/diff_diff.HonestDiD.html", "api/diff_diff.PreTrendsPower.html"];
  check("the explanation links to the diagnostics", String(hrefs) === String(expected), `${hrefs}`);

  view.$("#dd-reset").click();
  view.$("#dd-chart").dispatchEvent(new view.window.MouseEvent("pointermove", { clientX: 780 }));
  const tip = () => view.$("#dd-tip").textContent;
  const shown = () => view.$("#dd-points").rows[6].cells[2].textContent;
  const first = tip();
  view.slide("effect", 8);
  const treated = Number(tip().match(/Treated ([\d.]+)/)[1]);
  check("the open tooltip follows the sliders", tip() !== first && near(treated, Number(shown())), tip());

  view.slide("noise", 0.25);
  const noise = [view.$("#dd-noise-value").textContent, view.$("#dd-noise").getAttribute("aria-valuetext")];
  check("the noise slider shows quarter steps", String(noise) === "0.25,0.25", `${noise}`);

  // chart.html alone, as when homepage.js cannot be loaded.
  const alone = new JSDOM(page(source, true), { runScripts: "dangerously" }).window;
  const classes = alone.document.documentElement.classList;
  const hidden = classes.contains("dd-js");
  await new Promise((resolve) => alone.addEventListener("load", resolve));
  check("without homepage.js the static chart comes back", hidden && !classes.contains("dd-js"));

  const unlinked = open(source, WIDE, { links: false });
  unlinked.slide("drift", 2.5);
  const text = unlinked.$("#dd-explanation");
  check("without a link target the name stays as text", !text.querySelector("a") && text.textContent.includes("Honest DiD"));
}

// --- The built site --------------------------------------------------------
if (mode === "--built") {
  const read = (name) => new JSDOM(readFileSync(`${BUILT}/${name}`, "utf8")).window.document;
  const files = (document) => [
    document.querySelector('script[src*="homepage.js"]'),
    document.querySelector('link[href*="homepage.css"]'),
  ];
  const home = read("index.html");
  const [script, style] = files(home);
  check("the homepage loads the script, deferred, and the styles", Boolean(script?.hasAttribute("defer") && style));
  check("an inner page loads neither", files(read("quickstart.html")).every((file) => !file));
  check("the homepage has one chart", home.querySelectorAll("#dd-chart").length === 1);
  check("the homepage has one h1", home.querySelectorAll("h1").length === 1);
  for (const name of ["HonestDiD", "PreTrendsPower"]) {
    const href = home.querySelector(`.bd-article a[href*="diff_diff.${name}.html"]`)?.getAttribute("href");
    check(`the link to ${name} resolves`, Boolean(href) && existsSync(`${BUILT}/${href.split("#")[0]}`), `${href}`);
  }
}

if (failures) {
  console.error(`${failures} homepage chart check(s) failed`);
  process.exit(1);
}
console.log("All homepage chart checks passed");
