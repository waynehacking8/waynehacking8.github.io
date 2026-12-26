// A phone on a slow line with nothing cached: what a page sends before it is loaded, who it waits for, and how fast a tap changes the page.
// Run through drive.sh (it fills __BASE__). Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const PICTURES_KB = 400, ANSWER_MS = 4000, TAP_MS = 2000;  // far apart, so that a slow machine cannot blur which of the two it was
const page = task.page("p1");
const checks = [];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
await page.cdp("Network.enable", {});
await page.cdp("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 3, mobile: true });
await page.cdp("Emulation.setFocusEmulationEnabled", { enabled: true });  // the links on screen are watched only in a page that draws
await page.cdp("Network.setCacheDisabled", { cacheDisabled: true });
for (const path of ["/", "/blog/", "/patches/"]) {
  await page.goto(BASE + path, { timeout: 60000 });
  const saw = await page.evaluate(() => {
    const end = performance.getEntriesByType("navigation")[0].loadEventStart || Infinity;
    const sent = performance.getEntriesByType("resource").filter((r) => r.startTime < end);
    return {
      pictures: Math.round(sent.filter((r) => /\.(webp|png|jpe?g|avif)$/.test(new URL(r.name).pathname)).reduce((sum, r) => sum + r.transferSize, 0) / 1024),
      held: sent.filter((r) => r.renderBlockingStatus === "blocking" && /\.css$/.test(new URL(r.name).pathname)).map((r) => r.name),
      foreign: sent.filter((r) => new URL(r.name).origin !== location.origin).map((r) => r.name),
    };
  });
  checks.push({ name: `${path} sends at most ${PICTURES_KB} KB of pictures before it is loaded`, ok: saw.pictures > 0 && saw.pictures <= PICTURES_KB, detail: `${saw.pictures} KB` });
  checks.push({ name: `${path} waits for no stylesheet before it shows`, ok: !saw.held.length, detail: saw.held.join(" ") });
  checks.push({ name: `${path} asks no other host for anything before it is loaded`, ok: !saw.foreign.length, detail: saw.foreign.join(" ") });
}
await page.goto(`${BASE}/`, { timeout: 60000 });
await wait(3000);
// Every answer is late from here on: only a page that is there already can change sooner.
await page.cdp("Network.emulateNetworkConditions", { offline: false, latency: ANSWER_MS, downloadThroughput: -1, uploadThroughput: -1 });
const ms = await page.evaluate(async () => {
  const link = [...document.querySelectorAll(".pb-main a[href]")].find((a) => a.pathname === "/blog/" && a.checkVisibility());
  const from = performance.now();
  link.click();
  while (location.pathname !== "/blog/" && performance.now() - from < 9000) await new Promise((r) => requestAnimationFrame(r));
  return Math.round(performance.now() - from);
});
checks.push({ name: `a tap changes the page within ${TAP_MS} ms on a line that answers after ${ANSWER_MS}`, ok: ms <= TAP_MS, detail: `${ms} ms` });
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
