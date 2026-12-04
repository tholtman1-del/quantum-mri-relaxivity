// Render media/explainer/index.html frame by frame (deterministic clock) and encode to MP4 with ffmpeg.
//
//   node render.mjs --data data.json --out explainer.mp4 [--fps 30] [--stills 3,12,40]
//
// Needs: puppeteer-core (npm), Google Chrome, ffmpeg.
import { spawn } from "node:child_process";
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) =>
  a.startsWith("--") ? [...acc, [a.slice(2), arr[i + 1]]] : acc, []));
const here = dirname(fileURLToPath(import.meta.url));
const fps = +(args.fps || 30), total = +(args.duration || 95);
const html = readFileSync(join(here, "index.html"), "utf8").replace("__DATA__", readFileSync(args.data, "utf8"));
const page_path = join(mkdtempSync(join(tmpdir(), "explainer-")), "page.html");
writeFileSync(page_path, html);

const browser = await puppeteer.launch({
  executablePath: args.chrome || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: "new", args: ["--force-color-profile=srgb", "--hide-scrollbars"],
});
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
await page.goto("file://" + page_path);
await page.evaluate(async () => { if (window.fontsReady) await window.fontsReady; await document.fonts.ready; });
console.log("Archivo loaded:", await page.evaluate(() => document.fonts.check("800 40px Archivo")));

if (args.stills) {
  for (const t of args.stills.split(",").map(Number)) {
    await page.evaluate(tt => window.render(tt), t);
    await page.screenshot({ path: join(args.outdir || ".", `still_${String(t).padStart(5, "0")}.png`) });
  }
  await browser.close();
  process.exit(0);
}

const out = resolve(args.out);
const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-i", "-",
  "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
  { stdio: ["pipe", "inherit", "inherit"] });
const n = Math.round(total * fps);
const t0 = Date.now();
for (let f = 0; f < n; f++) {
  await page.evaluate(tt => window.render(tt), f / fps);
  const buf = await page.screenshot({ type: "png" });
  if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once("drain", r));
  if (f % 300 === 0) console.log(`frame ${f}/${n}  (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
}
ff.stdin.end();
await new Promise(r => ff.on("close", r));
await browser.close();
console.log(`wrote ${out} in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
