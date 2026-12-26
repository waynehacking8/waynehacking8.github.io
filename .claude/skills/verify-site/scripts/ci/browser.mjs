// Runs the checks where ego-browser is not installed, as on GitHub's machines: taskSpace() with the part of its API the checks use.
// BROWSER=chromium (the default) or webkit, the engine of Safari, as an iPhone.
import { chromium, webkit, devices } from "playwright";

const phone = process.env.BROWSER === "webkit";

// What the checks ask Chromium for by CDP, said to WebKit in Playwright's words.
const forWebkit = (page) => {
  const said = {
    "Emulation.setDeviceMetricsOverride": ({ width, height }) => page.setViewportSize({ width, height }),
    "Emulation.clearDeviceMetricsOverride": () => {},
    "Emulation.setFocusEmulationEnabled": () => {},  // Playwright's pages all draw
    "Emulation.setEmulatedMedia": ({ features }) => page.emulateMedia({ reducedMotion: features[0]?.value || "no-preference" }),
    "Page.addScriptToEvaluateOnNewDocument": ({ source }) => page.addInitScript(source),
    // WebKit has no switch for it, so the server's answer forbids every script.
    "Emulation.setScriptExecutionDisabled": ({ value }) => value
      ? page.route((url) => url.pathname.endsWith("/"), async (route) => {
        const answer = await route.fetch();
        await route.fulfill({ response: answer, headers: { ...answer.headers(), "content-security-policy": "script-src 'none'" } });
      })
      : page.unrouteAll(),
  };
  return async (name, given) => {
    if (!said[name]) throw new Error(`${name} has no counterpart for WebKit in ci/browser.mjs`);
    return said[name](given);
  };
};

// A page that does not finish loading says which files it still waits for; Playwright's own message names only the address.
// Playwright's WebKit withholds the load event from about 1 page in 500 that has everything (microsoft/playwright#42604). Such a
// page never tells a screenshot that its fonts are there either, so it is loaded again once its own late work has run
// (window.pbStyles) and no file has been on its way for two seconds.
const tellsWaits = (page) => {
  const goto = page.goto.bind(page);
  return async (url, options) => {
    let opened = false;
    const open = new Set();
    const on = {
      framenavigated: (frame) => { opened ||= frame === page.mainFrame(); },
      request: (r) => open.add(r), requestfinished: (r) => open.delete(r), requestfailed: (r) => open.delete(r),
    };
    for (const name in on) page.on(name, on[name]);
    const end = Date.now() + (options?.timeout ?? 120000);
    try {
      let answer = await goto(url, { ...options, waitUntil: "domcontentloaded" });
      for (let quiet = 0; ;) {
        let timer;
        const state = await Promise.race([
          page.evaluate(async () => document.readyState === "complete" ? "loaded" : Promise.race([window.pbStyles?.then(() => "ready"), new Promise((r) => setTimeout(r, 50))])),
          new Promise((r) => { timer = setTimeout(r, Math.max(0, end - Date.now()), "late"); }),
        ]).finally(() => clearTimeout(timer));
        if (state === "loaded") return answer;
        if (state === "late" || Date.now() > end) throw new Error(`${url} did not finish loading in time`);
        quiet = state === "ready" && !open.size ? quiet || Date.now() : 0;
        if (quiet && Date.now() - quiet > 2000) {
          console.error(`${url} has everything, and WebKit withheld its load event: loading it again`);
          answer = await page.reload({ waitUntil: "domcontentloaded", timeout: Math.max(1, end - Date.now()) });
          quiet = 0;
        }
        await new Promise((r) => setTimeout(r, 50));
      }
    } catch (error) {
      console.error(`${url} ${opened ? "opened" : "did not open"} and waits for: ${[...open].map((r) => r.url()).join(" ") || "no file"}`);
      throw error;
    } finally { for (const name in on) page.off(name, on[name]); }
  };
};

export const taskSpace = async () => {
  const browser = phone ? await webkit.launch() : await chromium.launch({ channel: "chromium" });
  const open = async () => {
    // A context is a window of its own: Chromium draws a tab that is not in front of its window once a second.
    // With a viewport of its own Playwright puts its size back at every screenshot.
    const context = await browser.newContext(phone ? devices["iPhone 13"] : { viewport: null });
    const page = await context.newPage();
    page.setDefaultTimeout(120000);  // without a graphics card a frame can take seconds, and a click waits for several
    if (phone) return Object.assign(page, { cdp: forWebkit(page), goto: tellsWaits(page) });
    const session = await context.newCDPSession(page);
    await session.send("Page.enable");  // without it addScriptToEvaluateOnNewDocument does nothing
    // ego-browser keeps the page's own click(selector, { label }); Playwright ignores the label.
    return Object.assign(page, { cdp: (name, given) => session.send(name, given) });
  };
  const first = await open();
  return { phone, page: () => first, newPage: open, finish: () => browser.close() };
};
