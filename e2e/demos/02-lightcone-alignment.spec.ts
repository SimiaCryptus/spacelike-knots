import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoDragCompass,
  demoSelect,
  demoSetRange,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForCoasterReady,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "In Knot Coaster, gravity points along the Minkowski time axis. Changing which direction is up transforms the exact same knot into completely different roller coasters.",
  timelike:
    "Choosing Max Timelike stretches the knot vertically along gravity, turning it into a towering dive coaster with steep plunges.",
  spacelike:
    "Switching to Max Spacelike flattens the track horizontally into a wide, sweeping banked twister.",
  headchoppers:
    "Max Headchoppers searches the sphere for orientations that stack track strands directly overhead, maximizing thrilling near-misses.",
  compass:
    "You can also drag directly across the Spherical Alignment Compass heatmap to tilt gravity smoothly in real time and watch tunnels carve themselves live.",
  slopeAndCut:
    "Adjust the lightcone slope slider to tune steepness, or slice the ground plane into Deep Caverns for dramatic subterranean runs.",
  closing:
    "Every tilt immediately updates the Ride Rating card. Next, we open Split Lab to watch the live Minkowski Causal Matrix track the train.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "02-lightcone-alignment",
    title: "Episode 2 — Lightcone Alignment & Gravity Compass",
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

test("Episode 2: Lightcone alignment objectives, spherical compass drag, and tunnel cuts", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 2",
    title: "Lightcone Alignment & Gravity Compass",
    subtitle:
      "Compare Timelike, Spacelike, Headchopper, and Airtime orientations and drag the spherical heatmap to tilt gravity live.",
    commands: ["Max Timelike", "Max Spacelike", "Headchoppers", "Gravity Compass"],
  });

  await page.goto(`${appUrl}?cam=orbit`);
  await waitForCoasterReady(page);
  await expect(page.locator("#align-method-select")).toBeVisible();

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.timelike, async () => {
    await demoSelect(page, page.locator("#align-method-select"), "timelike", paced, 500);
    await page.waitForTimeout(paced ? 900 : 250);
  });
  await demo.capture(
    page,
    "align-max-timelike",
    "Max Timelike alignment stands the knot tall along gravity for dramatic vertical drops.",
  );

  await narrator.speakDuring(page, NARRATION.spacelike, async () => {
    await demoSelect(page, page.locator("#align-method-select"), "spacelike", paced, 500);
    await page.waitForTimeout(paced ? 900 : 250);
  });
  await demo.capture(
    page,
    "align-max-spacelike",
    "Max Spacelike alignment flattens the knot into a wide horizontal twister.",
  );

  await narrator.speakDuring(page, NARRATION.headchoppers, async () => {
    await demoSelect(page, page.locator("#align-method-select"), "headchoppers", paced, 500);
    await page.waitForTimeout(paced ? 900 : 250);
  });
  await demo.capture(
    page,
    "align-headchoppers",
    "Max Headchoppers maximizes vertical overpass crossings, highlighted with magenta causal arcs.",
  );

  await narrator.speakDuring(page, NARRATION.compass, async () => {
    await demoDragCompass(page, 0.35, 0.35, 0.72, 0.58, paced);
  });
  await demo.capture(
    page,
    "spherical-compass-drag",
    "Dragging across the Spherical Alignment Compass smoothly tilts gravity and updates tunnels live.",
  );

  await narrator.speakDuring(page, NARRATION.slopeAndCut, async () => {
    await demoSetRange(page, "#param-coaster-c", 1.6, paced, 400);
    await demoClick(page, page.locator("#btn-cut-deep"), paced, 500);
    await page.waitForTimeout(paced ? 800 : 200);
  });
  await demo.capture(
    page,
    "deep-caverns-cut",
    "Deep Caverns slices the ground plane high through the knot to create long illuminated underground tunnels.",
  );

  await narrator.say(page, NARRATION.closing);
  await showOutroSplash(page, narrator);
});
