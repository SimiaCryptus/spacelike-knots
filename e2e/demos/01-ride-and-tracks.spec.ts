import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoSelect,
  installDemoCursor,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForCoasterReady,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Welcome to Knot Coaster. Every track opens straight in the front seat of a moving steel roller coaster sculpted from a closed three-dimensional knot.",
  chase:
    "Switch to Chase camera to watch the three-car train bank smoothly through curves and plunge into glowing underground tunnels.",
  orbit:
    "In Orbit view, the entire knotted sculpture, its support pillars, and its subterranean tunnel portals come into view at once.",
  colors:
    "Rails default to Lightcone Zone coloring: crimson for steep timelike drops, gold for forty-five-degree null plunges, and emerald for sweeping spacelike turns. You can also color by G-force or speed.",
  presets:
    "Try any curated track preset with one click—like the Figure-Eight Headchopper, packed with overhead near-misses, or the Cinquefoil Hypercoaster.",
  flyby:
    "Switch to Flyby camera for a dramatic trackside angle watching the train roar through an overpass or tunnel portal.",
  closing:
    "Next, we explore the Lightcone Alignment Lab and Spherical Gravity Compass to discover how tilting gravity transforms a knot's ride feel.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "01-ride-and-tracks",
    title: "Episode 1 — Front-Seat Ride & Curated Tracks",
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

test("Episode 1: Front-seat POV ride, camera modes, rail color heatmaps, and curated presets", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 1",
    title: "Front-Seat Ride & Curated Tracks",
    subtitle:
      "Hop straight into Ride POV, switch camera views, color rails by lightcone or G-force, and try curated knotted coasters.",
    commands: ["Ride POV", "Chase / Orbit / Flyby", "G-Force Heat", "Curated Presets"],
  });

  await page.goto(appUrl);
  await waitForCoasterReady(page);
  await expect(page.locator("#panel-coaster-view")).toBeVisible();

  await narrator.say(page, NARRATION.intro);
  await demo.capture(
    page,
    "ride-pov-trefoil",
    "Knot Coaster launches directly in Ride POV on the pre-relaxed Subterranean Trefoil with live speed, G-force, and zone telemetry.",
  );

  await narrator.speakDuring(page, NARRATION.chase, async () => {
    await demoClick(page, page.locator("#btn-coaster-chase"), paced, 500);
    await page.waitForTimeout(paced ? 1400 : 250);
  });
  await demo.capture(
    page,
    "chase-camera",
    "Chase camera follows behind the articulated three-car train as it banks through curves and tunnels.",
  );

  await narrator.speakDuring(page, NARRATION.orbit, async () => {
    await demoClick(page, page.locator("#btn-coaster-orbit"), paced, 500);
    await page.waitForTimeout(paced ? 900 : 200);
  });
  await demo.capture(
    page,
    "orbit-sculpture",
    "Orbit view reveals the full knotted track, support pillars, translucent ground cut, and glowing underground tunnels.",
  );

  await narrator.speakDuring(page, NARRATION.colors, async () => {
    await demoSelect(page, page.locator("#coaster-color-select"), "gforce", paced, 400);
    await page.waitForTimeout(paced ? 900 : 200);
  });
  await demo.capture(
    page,
    "gforce-rail-coloring",
    "G-Force Heat coloring highlights blue airtime crests, green cruising arcs, and orange-red high-G valleys.",
  );

  await narrator.speakDuring(page, NARRATION.presets, async () => {
    await demoClick(
      page,
      page.locator('[data-coaster-preset="fig8-chopper"]'),
      paced,
      500,
    );
    await page.waitForTimeout(paced ? 900 : 250);
    await demoClick(
      page,
      page.locator('[data-coaster-preset="cinque-hyper"]'),
      paced,
      500,
    );
    await page.waitForTimeout(paced ? 900 : 250);
  });
  await demo.capture(
    page,
    "cinquefoil-hypercoaster",
    "The Cinquefoil Hypercoaster preset combines a closed (2,5) torus knot with tangent-null steep plunges.",
  );

  await narrator.speakDuring(page, NARRATION.flyby, async () => {
    await demoClick(page, page.locator("#btn-coaster-flyby"), paced, 500);
    await page.waitForTimeout(paced ? 1400 : 250);
  });
  await demo.capture(
    page,
    "flyby-camera",
    "Flyby camera frames the passing train from a trackside vantage near an overpass or tunnel portal.",
  );

  await narrator.say(page, NARRATION.closing);
  await showOutroSplash(page, narrator);
});
