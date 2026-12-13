import path from "node:path";
import type { Page } from "@playwright/test";
import {
  createDemoHarness,
  createThreeVendorConfig,
  demoClick,
  demoClickPoint,
  demoDragCanvas,
  demoHoverPoint,
  demoPressKey,
  demoSelect,
  demoSetRange as kitDemoSetRange,
  demoType,
  installDemoCursor,
  type EpisodeContext,
} from "@cognotik/e2e-demo-kit";

export {
  demoClick,
  demoClickPoint,
  demoDragCanvas,
  demoHoverPoint,
  demoPressKey,
  demoSelect,
  demoType,
  installDemoCursor,
  type EpisodeContext,
};

const E2E_ROOT = path.resolve(import.meta.dirname, "..");
const REPO_ROOT = path.resolve(E2E_ROOT, "..");

const threeVendor = createThreeVendorConfig(
  E2E_ROOT,
  "https://unpkg.com/three@0.160.0/",
);

export const harness = createDemoHarness({
  projectName: "Knot Coaster",
  brandLabel: "Knot Coaster · Relativistic 3D Roller Coaster Sim",
  repoRoot: REPO_ROOT,
  repoUrl: "https://games.cognotik.com/games/spacelike-knots/index.html",
  installCmd: "npx http-server -p 8080",
  defaultTheme: "mainMenu",
  server: {
    vendorMounts: threeVendor.vendorMounts,
    htmlRewrites: [
      ...threeVendor.htmlRewrites,
      // Strip external game-bar script during isolated static server runs
      {
        from: /<script src="\/js\/game-bar\.js" defer><\/script>/g,
        to: "",
      },
    ],
  },
});

export const {
  DEMO_ROOT,
  SERIES_DIR,
  setupEpisode,
  defineEpisode,
  showIntroSplash,
  showOutroSplash,
  buildSeriesIndex,
} = harness;

/** Wait until TensorFlow.js, Three.js CoasterViewer, and initial track are ready. */
export async function waitForCoasterReady(page: Page): Promise<void> {
  await page.waitForSelector("#loading.hidden", {
    state: "attached",
    timeout: 25_000,
  });
  await page.waitForFunction(
    () => {
      const speed = document.getElementById("metric-coaster-speed")?.textContent ?? "";
      return speed.includes("km/h");
    },
    undefined,
    { timeout: 20_000 },
  );
  await page.evaluate(
    () =>
      new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      ),
  );
}

/** Smoothly drag across the Spherical Alignment Compass canvas. */
export async function demoDragCompass(
  page: Page,
  fromU: number,
  fromV: number,
  toU: number,
  toV: number,
  paced: boolean,
): Promise<void> {
  const box = await page.locator("#alignment-compass-canvas").boundingBox();
  if (!box) return;
  const x0 = Math.round(box.x + box.width * fromU);
  const y0 = Math.round(box.y + box.height * fromV);
  const x1 = Math.round(box.x + box.width * toU);
  const y1 = Math.round(box.y + box.height * toV);
  const steps = paced ? 20 : 4;
  await page.mouse.move(x0, y0);
  if (paced) {
    await page.evaluate(
      ([x, y]) => (window as any).__demoCursorMove?.(x, y),
      [x0, y0],
    );
    await page.waitForTimeout(150);
  }
  await page.mouse.down({ button: "left" });
  for (let i = 1; i <= steps; i++) {
    const nx = Math.round(x0 + ((x1 - x0) * i) / steps);
    const ny = Math.round(y0 + ((y1 - y0) * i) / steps);
    await page.mouse.move(nx, ny);
    if (paced) {
      await page.evaluate(
        ([x, y]) => (window as any).__demoCursorMove?.(x, y),
        [nx, ny],
      );
      await page.waitForTimeout(24);
    }
  }
  await page.mouse.up({ button: "left" });
  if (paced) await page.waitForTimeout(300);
}

/** Smoothly set a range slider input by CSS selector. */
export async function demoSetRange(
  page: Page,
  selector: string,
  value: number,
  paced: boolean,
  postDelayMs = 400,
): Promise<void> {
  await kitDemoSetRange(page, page.locator(selector), value, paced, postDelayMs);
}
