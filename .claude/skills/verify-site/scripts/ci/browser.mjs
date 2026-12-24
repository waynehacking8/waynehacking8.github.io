// Runs the checks where ego-browser is not installed, as on GitHub's machines: taskSpace() with the part of its API the checks use.
// BROWSER=chromium (the default) or webkit, the engine of Safari, as an iPhone.
import { chromium, webkit, devices } from "playwright";

const phone = process.env.BROWSER === "webkit";

// What the checks ask Chromium for by CDP, said to WebKit in Playwright's words.
const forWebkit = (page) => {
  const said = {
    "Emulation.setDeviceMetricsOverride": ({ width, height }) => page.setViewportSize({ width, height }),
    "Emulation.clearDeviceMetricsOverride": () => {},
    "Emulation.setEmulatedMedia": ({ features }) => page.emulateMedia({ reducedMotion: features[0]?.value || "no-preference" }),
    "Page.addScriptToEvaluateOnNewDocument": ({ source }) => page.addInitScript(source),
  };
  return async (name, given) => {
    if (!said[name]) throw new Error(`${name} has no counterpart for WebKit in ci/browser.mjs`);
    return said[name](given);
  };
};

export const taskSpace = async () => {
  const browser = phone ? await webkit.launch() : await chromium.launch({ channel: "chromium" });
  const context = await browser.newContext(phone ? devices["iPhone 13"] : {});
  const open = async () => {
    const page = await context.newPage();
    if (phone) return Object.assign(page, { cdp: forWebkit(page) });
    const session = await context.newCDPSession(page);
    // ego-browser keeps the page's own click(selector, { label }); Playwright ignores the label.
    return Object.assign(page, { cdp: (name, given) => session.send(name, given) });
  };
  const first = await open();
  return { phone, page: () => first, newPage: open, finish: () => browser.close() };
};
