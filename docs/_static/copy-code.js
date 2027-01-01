/* A copy button on every code block of the documentation.
 *
 * Blocks that only show output or formulas get none: Sphinx marks them as
 * "text" or "none", and nbsphinx gives cell output no language. A literal
 * block without a language ("default") counts as code when Pygments could
 * read it as Python, which leaves highlighted tokens in the markup.
 * In examples with Python prompts (>>> and ...), the button copies the code
 * without the prompts and without the printed results.
 */
(() => {
  "use strict";
  const LANGUAGES = ["python", "ipython3", "default", "bash", "r", "json"];
  const ICON =
    '<svg viewBox="0 0 16 16" aria-hidden="true">' +
    '<path class="dd-copy-idle" d="M5.5 5.5h8v8h-8zM10.5 5.5v-3h-8v8h3"/>' +
    '<path class="dd-copy-done" d="M2.5 8.5l3.5 3.5 7.5-8"/></svg>';

  // Screen readers hear the result from here.
  const status = document.createElement("div");
  status.className = "dd-copy-status";
  status.setAttribute("role", "status");
  document.body.append(status);

  function codeOf(pre) {
    // Pygments marks prompts with the class "gp". Other text that only looks
    // like a prompt is part of the code.
    const copy = pre.cloneNode(true);
    const prompts = copy.querySelectorAll(".gp");
    for (const prompt of prompts) prompt.textContent = "\0";
    const lines = copy.textContent.replace(/\n+$/, "").split("\n");
    if (!prompts.length) return lines.join("\n");
    return lines
      .filter((line) => line.startsWith("\0"))
      .map((line) => line.slice(1))
      .join("\n");
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // No clipboard access, for example on a page opened without HTTPS.
      const area = document.createElement("textarea");
      area.value = text;
      area.style.cssText = "position:fixed;top:0;opacity:0";
      document.body.append(area);
      area.select();
      let copied = false;
      try {
        copied = document.execCommand("copy");
      } catch {
        // Reported below as "Not copied".
      }
      area.remove();
      return copied;
    }
  }

  function addButton(block, pre) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "dd-copy";
    button.title = "Copy";
    button.innerHTML = `${ICON}<span>Copy</span>`;
    const label = button.querySelector("span");
    let reset;
    button.addEventListener("click", async () => {
      const copied = await copy(codeOf(pre));
      button.focus();
      label.textContent = copied ? "Copied" : "Not copied";
      button.title = label.textContent;
      status.textContent = label.textContent;
      button.classList.toggle("dd-copied", copied);
      button.classList.toggle("dd-copy-failed", !copied);
      clearTimeout(reset);
      reset = setTimeout(() => {
        label.textContent = button.title = "Copy";
        status.textContent = "";
        button.classList.remove("dd-copied", "dd-copy-failed");
      }, 1600);
    });
    block.classList.add("dd-has-copy");
    block.append(button);
  }

  const selector = LANGUAGES.map((name) => `.highlight-${name} > .highlight`).join(",");
  for (const block of document.querySelectorAll(selector)) {
    const pre = block.querySelector("pre");
    const isDefault = block.parentElement.classList.contains("highlight-default");
    if (pre && (!isDefault || pre.querySelector("span[class]"))) addButton(block, pre);
  }
})();
