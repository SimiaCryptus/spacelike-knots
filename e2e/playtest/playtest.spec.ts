import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  DEFAULT_CALIBRATION_TIERS,
  DemoNarrator,
  DemoReport,
  DemoTimeline,
  SKILL_PROFILES,
  buildPlaytestConfigUrl,
  createSeededRng,
  getDifficultyMeta,
  installDemoCursor,
  startStaticServer,
  summarizePlaytestTrials,
  writePlaytestArtifacts,
  type PlaytestConfigSnapshot,
  type PlaytestLiveMetrics,
  type PlaytestTrialRecord,
  type SkillProfileName,
  type TrialOutcome,
} from "@cognotik/e2e-demo-kit";
import {
  DEMO_ROOT,
  demoDragCompass,
  harness,
  showIntroSplash,
  showOutroSplash,
  waitForCoasterReady,
} from "../fixtures/demoHarness.ts";

const PLAYTEST_DIR = path.join(DEMO_ROOT, "playtest");
const TRIALS_PER_TIER = Math.max(
  1,
  Number.parseInt(process.env.PLAYTEST_TRIALS ?? "3", 10) || 3,
);
const TIERS = (process.env.PLAYTEST_TIERS ?? DEFAULT_CALIBRATION_TIERS.join(","))
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const MAX_TRIAL_MS = Math.max(
  6_000,
  Number.parseInt(process.env.PLAYTEST_MAX_TRIAL_MS ?? "14000", 10) || 14_000,
);

const NARRATION = {
  intro:
    "Welcome to the Knot Coaster difficulty calibration report. A fair Playwright rider tilts the relativistic alignment compass and evaluates live speed, tunnels, and G-force comfort across difficulty tiers.",
  grade3:
    "At Grade 3, a gentler lightcone slope, wider tunnels, and a generous 6.5G comfort envelope keep the trefoil coaster smooth and approachable.",
  normal:
    "At Grade 10 Normal, unit lightcone slope c equals 1.0 and standard tunnel clearance set the balanced relativistic physics baseline.",
  insane:
    "At Insane difficulty, a steep torus-helix knot, narrow tunnels, tight c, and a strict 3.1G comfort ceiling challenge coaster design.",
  outro:
    "All trial statistics, difficulty curves, and clickable configuration links are captured in the companion HTML report.",
} as const;

let coasterBooted = false;

async function runCoasterTrial(
  page: Page,
  appUrl: string,
  difficultyId: string,
  seed: string,
  skill: SkillProfileName,
  options?: { maxMs?: number; captureMid?: (label: string) => Promise<void> },
): Promise<PlaytestTrialRecord> {
  const rng = createSeededRng(`${difficultyId}:${seed}:${skill}`);
  const startedAt = Date.now();

  if (!coasterBooted) {
    const queryUrl = buildPlaytestConfigUrl(appUrl, {
      difficultyId,
      seed,
    });
    await page.goto(queryUrl, { waitUntil: "domcontentloaded" });
    await waitForCoasterReady(page);
    await page.waitForFunction(() => Boolean((window as any).__cognotikPlaytest));
    coasterBooted = true;
  } else {
    // Switch difficulty cleanly via the live UI selector to avoid 15x TF.js cold reloads
    await page.locator("#difficulty-select").selectOption(difficultyId);
    await page.waitForTimeout(350);
  }

  let moves = 0;
  // Fair coaster engineer tilts the spherical alignment compass with two human-like drags
  const u0 = 0.35 + rng() * 0.25;
  const v0 = 0.35 + rng() * 0.25;
  const u1 = 0.4 + rng() * 0.3;
  const v1 = 0.3 + rng() * 0.3;
  await demoDragCompass(page, u0, v0, u1, v1, false);
  moves += 1;
  await page.waitForTimeout(450);

  if (options?.captureMid) {
    await options.captureMid(`${difficultyId} (${seed})`);
  }

  // Let the coaster ride and sample telemetry
  await page.waitForTimeout(Math.min(1200, Math.max(400, (options?.maxMs ?? MAX_TRIAL_MS) * 0.2)));

  const finalSnap = await page.evaluate(() => {
    const pt = (window as any).__cognotikPlaytest;
    return {
      cfg: pt.getConfig() as PlaytestConfigSnapshot,
      metrics: pt.getMetrics() as PlaytestLiveMetrics,
    };
  });

  const outcome: TrialOutcome = (finalSnap.metrics.mistakes ?? 0) === 0 ? "won" : "lost";

  return {
    gameId: "spacelike-knots",
    difficultyId,
    difficultyRank: getDifficultyMeta(difficultyId).rank,
    levelOrMode: finalSnap.cfg.levelOrMode ?? "sub-trefoil",
    seed,
    skillProfile: skill,
    outcome,
    score: finalSnap.metrics.score,
    elapsedMs: Math.max(100, Date.now() - startedAt),
    moves: Math.max(moves, finalSnap.metrics.moves ?? 0),
    progress: finalSnap.metrics.progress ?? 0,
    mistakes: finalSnap.metrics.mistakes ?? 0,
    configUrl: buildPlaytestConfigUrl("../../index.html", {
      difficultyId,
      seed,
    }),
    params: finalSnap.cfg.params,
    custom: finalSnap.metrics.custom,
    timestamp: new Date().toISOString(),
  };
}

test.describe("Knot Coaster — Fair Playtest & Difficulty Calibration", () => {
  test("runs multi-seed difficulty benchmark and builds narrated HTML analysis report", async ({
    page,
  }) => {
    test.setTimeout(300_000);
    const server = await (harness.config.startServer
      ? harness.config.startServer()
      : startStaticServer({
          rootDir: harness.config.repoRoot,
          ...(harness.config.server ?? {}),
        }));

    const timeline = new DemoTimeline({
      slug: "playtest",
      title: "Knot Coaster — Difficulty Playtest & Calibration",
    });
    const report = new DemoReport({
      demoDir: PLAYTEST_DIR,
      demoRoot: DEMO_ROOT,
      slug: "playtest",
      title: "Knot Coaster — Difficulty Playtest & Calibration Report",
      projectName: "Knot Coaster",
      tokensCssPath: harness.config.tokensCssPath,
      timeline,
    });
    const narrator = new DemoNarrator({
      demoDir: PLAYTEST_DIR,
      ...(harness.config.narrator ?? {}),
    });

    report.init();
    await installDemoCursor(page);
    await narrator.prerender(Object.values(NARRATION));
    narrator.start();

    const trials: PlaytestTrialRecord[] = [];

    try {
      await showIntroSplash(page, narrator, {
        badge: "Playtest Analysis",
        title: "Knot Coaster",
        subtitle: "Fair Simulated Coaster Engineer · Empirical Difficulty Calibration",
        commands: ["playtest:bench", "playtest:report"],
      });

      report.startSection("Empirical Benchmark Sweep");
      report.logNarration(NARRATION.intro);

      const showcaseTiers = new Set(["grade-3", "grade-10", "insane"]);
      for (const tier of TIERS) {
        for (let i = 0; i < TRIALS_PER_TIER; i += 1) {
          const seed = `cal-${String(i + 1).padStart(2, "0")}`;
          const isShowcase = i === 0 && showcaseTiers.has(tier);
          const rec = await runCoasterTrial(page, server.url, tier, seed, "average", {
            captureMid: isShowcase
              ? async (label) => {
                  await report.capture(
                    page,
                    `mid-${tier}`,
                    `3D coaster telemetry and alignment at ${label}.`,
                  );
                }
              : undefined,
          });
          trials.push(rec);
        }
      }
      report.endSection("passed");

      report.startSection("Difficulty Contrast Showcase");
      for (const [tier, line] of [
        ["grade-3", NARRATION.grade3],
        ["grade-10", NARRATION.normal],
        ["insane", NARRATION.insane],
      ] as const) {
        report.logNarration(line);
        await narrator.speakDuring(page, line, async () => {
          await runCoasterTrial(page, server.url, tier, "showcase-01", "average", {
            maxMs: narrator.enabled ? 7000 : 2500,
          });
        });
        await report.capture(
          page,
          `showcase-${tier}`,
          `End-of-clip coaster view at ${getDifficultyMeta(tier).label}.`,
        );
      }
      report.endSection("passed");

      const summary = summarizePlaytestTrials(trials, {
        gameId: "spacelike-knots",
        gameTitle: "Knot Coaster",
        archetype: "3D Relativistic Physics Sandbox",
        scoringMode: "endless-score",
        notes: [
          `Fair compass-dragging coaster engineer (average profile: ${SKILL_PROFILES.average.reactionMs}ms latency) testing live G-force comfort, speed, and tunnels.`,
          `Tested ${TRIALS_PER_TIER} seeded trials across ${TIERS.length} difficulty tiers.`,
        ],
      });
      writePlaytestArtifacts(PLAYTEST_DIR, trials, summary);
      report.attachPlaytestSummary(summary);

      report.startSection("Calibration Summary");
      report.logNarration(NARRATION.outro);
      await narrator.say(page, NARRATION.outro);
      await showOutroSplash(page, narrator);
      report.endSection("passed");

      expect(trials.length).toBeGreaterThan(0);
    } finally {
      const video = page.video();
      await page.close().catch(() => {});
      const rawVideoPath = video ? await video.path().catch(() => undefined) : undefined;
      if (narrator.enabled && rawVideoPath) {
        const composed = narrator.composeVideo(rawVideoPath);
        if (composed) {
          report.setVideo(composed);
        }
      }
      report.write();
      await server.stop();
    }
  });
});
