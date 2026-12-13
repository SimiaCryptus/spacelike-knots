import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoClickPoint,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForCoasterReady,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Nothing from the original Knot Topology Lab was removed. Click Split Lab in the top bar to place the three-dimensional roller coaster right beside its Minkowski Causal Matrix.",
  radar:
    "The green crosshair tracks the coaster train live along the diagonal. Bright red and blue islands mark timelike causal inversions—the exact spots where one strand of track passes directly over another.",
  jump:
    "Click any cell on the matrix to teleport the train straight to that point along the knot, or switch to Ride POV to experience that crossing up close.",
  groundTab:
    "Open the Ground and Tunnel tab for the interactive three-dimensional plane gizmo and elevation profile scrubber.",
  classic:
    "And whenever you want the original research workspace, click Classic Mode—or append classic equals one to the URL—to restore the classic three-column lab layout.",
  closing:
    "That is Knot Coaster: a full relativistic knot lab turned into a rideable three-dimensional and VR roller coaster playground.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "03-causal-radar-and-lab",
    title: "Episode 3 — Split Lab, Causal Radar & Classic Mode",
    narrationLines: Object.values(NARRATION),
  });
});

test.beforeEach(({}, testInfo) => {
  ep?.demo.startSection(testInfo.title);
});

test.afterEach(async ({ page }, testInfo) => {
  const video = page.video();
  if (video) rawVideoPath = await video.path();
  passed = testInfo.status === "passed";
  ep?.demo.endSection(passed ? "passed" : "failed", testInfo.duration);
});

test.afterAll(async () => {
  await ep?.stopAll(passed, rawVideoPath);
});

test("Episode 3: Split Lab with live Minkowski Causal Matrix, click-to-jump, ground gizmo, and Classic Mode", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 3",
    title: "Split Lab, Causal Radar & Classic Mode",
    subtitle:
      "Pair the 3D coaster with the live Minkowski Causal Matrix, click to jump the train, and switch to Classic Lab Mode.",
    commands: ["Split Lab", "Causal Radar", "Click-to-Jump", "Classic Mode (?classic=1)"],
  });

  await page.goto(`${appUrl}?cam=orbit`);
  await waitForCoasterReady(page);

  await narrator.speakDuring(page, NARRATION.intro, async () => {
    await demoClick(page, page.locator("#btn-layout-split"), paced, 500);
    await expect(page.locator("#matrix-canvas")).toBeVisible();
    await page.waitForTimeout(paced ? 800 : 250);
  });
  await demo.capture(
    page,
    "split-lab-causal-matrix",
    "Split Lab pairs the 3D roller coaster with the live Minkowski Causal Matrix and green train crosshair.",
  );

  await narrator.say(page, NARRATION.radar);

  await narrator.speakDuring(page, NARRATION.jump, async () => {
    const box = await page.locator("#matrix-canvas").boundingBox();
    if (box) {
      await demoClickPoint(
        page,
        Math.round(box.x + box.width * 0.65),
        Math.round(box.y + box.height * 0.35),
        paced,
      );
    }
    await demoClick(page, page.locator("#btn-coaster-ride"), paced, 400);
    await page.waitForTimeout(paced ? 1100 : 250);
  });
  await demo.capture(
    page,
    "split-lab-ride-pov",
    "Clicking a crossing cell teleports the train while Ride POV lets you plunge straight through the overpass.",
  );

  await narrator.speakDuring(page, NARRATION.groundTab, async () => {
    await demoClick(
      page,
      page.locator('.dock-tab:has-text("Ground & Tunnel")'),
      paced,
      450,
    );
    await expect(page.locator("#ground-gizmo-canvas")).toBeVisible();
    await page.waitForTimeout(paced ? 700 : 200);
  });
  await demo.capture(
    page,
    "ground-tunnel-gizmo",
    "The Ground & Tunnel panel provides a direct 3D normal/origin gizmo and live elevation profile scrubber.",
  );

  await narrator.speakDuring(page, NARRATION.classic, async () => {
    await demoClick(page, page.locator("#btn-layout-classic"), paced, 500);
    await expect(page.locator("#knot-canvas")).toBeVisible();
    await page.waitForTimeout(paced ? 800 : 250);
  });
  await demo.capture(
    page,
    "classic-lab-mode",
    "Classic Mode restores the original 3-column Knot Topology Lab layout with full optimizer and STL export controls.",
  );

  await narrator.say(page, NARRATION.closing);
  await showOutroSplash(page, narrator);
});
