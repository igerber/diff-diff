/* Checks docs/_static/copy-code.js: on small examples, and on built pages.
 *
 * Run from the repo root after a docs build:
 *   npm ci --prefix .github/scripts --ignore-scripts
 *   node .github/scripts/copy_code_smoke.mjs
 */
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";

const SCRIPT = readFileSync("docs/_static/copy-code.js", "utf8");
const BUILT = "docs/_build/html";

let failures = 0;
const check = (label, ok, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}: ${label}${ok || !detail ? "" : ` - ${detail}`}`);
  if (!ok) failures += 1;
};

function open(html, clipboard = true) {
  const { window } = new JSDOM(html, { runScripts: "outside-only" });
  const copied = [];
  Object.defineProperty(window.navigator, "clipboard", {
    value: {
      writeText: async (text) => {
        if (!clipboard) throw new Error("no access");
        copied.push(text);
      },
    },
  });
  window.eval(SCRIPT);
  return { document: window.document, copied };
}

const block = (language, code) =>
  `<div class="highlight-${language} notranslate"><div class="highlight"><pre>${code}\n</pre></div></div>`;
async function copyOf(language, code) {
  const { document, copied } = open(block(language, code));
  const button = document.querySelector("button.dd-copy");
  if (!button) return null;
  button.click();
  await new Promise((resolve) => setTimeout(resolve));
  check(`${language}: the button reports the copy`, button.textContent === "Copied", button.textContent);
  return copied[0];
}

const plain = await copyOf("python", "<span>x = 1</span>\n\nif x:\n    y = [...]");
check("python: copied as shown", plain === "x = 1\n\nif x:\n    y = [...]", JSON.stringify(plain));
const prompts = await copyOf(
  "default",
  '<span class="gp">&gt;&gt;&gt; </span>for i in x:\n<span class="gp">... </span>    print(i)\n1\n2\n<span class="gp">&gt;&gt;&gt;</span>\n<span class="gp">&gt;&gt;&gt; </span>y = 2'
);
check("prompts and results are left out", prompts === "for i in x:\n    print(i)\n\ny = 2", JSON.stringify(prompts));
const heredoc = await copyOf("bash", "cat &lt;&lt;EOF\n&gt;&gt;&gt; text\nEOF");
check("text that looks like a prompt is kept", heredoc === "cat <<EOF\n>>> text\nEOF", JSON.stringify(heredoc));
{
  const { document } = open(block("python", "x = 1"), false);
  document.querySelector(".dd-copy").click();
  await new Promise((resolve) => setTimeout(resolve));
  const button = document.querySelector(".dd-copy");
  check("a failed copy is shown", button.classList.contains("dd-copy-failed") && button.textContent === "Not copied");
  check("a failed copy is announced", document.querySelector("[role=status]").textContent === "Not copied");
}
check("plain literal blocks get no button", (await copyOf("default", "a formula = b")) === null);
check("output gets no button", (await copyOf("text", "ATT 5.1")) === null);

// --- Built pages: every code block has one button, and output has none -------
for (const page of ["index", "quickstart", "r_comparison", "api/_autosummary/diff_diff.SunAbraham", "tutorials/01_basic_did"]) {
  const html = readFileSync(`${BUILT}/${page}.html`, "utf8");
  const { document } = open(html);
  const count = (selector) => document.querySelectorAll(selector).length;
  const code = ":is(.highlight-python, .highlight-ipython3, .highlight-bash, .highlight-r, .doctest)";
  const blocks = count(`${code} > .highlight`);
  check(`${page}: ${blocks} code blocks, one button each`, blocks > 0 && count(`${code} > .highlight > .dd-copy`) === blocks);
  check(`${page}: none on output`, count(":is(.nboutput, .prompt, .highlight-text, .highlight-none) .dd-copy") === 0);
  check(`${page}: loads the script, deferred`, document.querySelector('script[src*="copy-code.js"]')?.hasAttribute("defer"));
}

if (failures) {
  console.error(`${failures} copy button check(s) failed`);
  process.exit(1);
}
console.log("All copy button checks passed");
