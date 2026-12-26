import {
  DEFAULT_DIFFICULTY,
  describeDifficulty,
  interpolateDifficulty,
  pickDifficultyTier,
} from './difficultySync.js';

/**
 * Knot Coaster (Spacelike Knots) 11-level difficulty calibration.
 * Anchored at `grade-10` (Normal): c=1.0, tunnelRadius=2.6, preset='sub-trefoil'.
 * Lower grades widen tunnel clearance, soften relativistic lightcone slope `c`,
 * and relax G-force comfort & alignment targets.
 * Challenge tiers tighten `c`, shrink tunnel clearance, introduce complex knots,
 * and raise G-force & alignment precision demands.
 */

const PRESET_TIERS = Object.freeze({
  'grade-3': 'sub-trefoil',
  'grade-6': 'sub-trefoil',
  'grade-10': 'sub-trefoil',
  hard: 'fig8-chopper',
  'very-hard': 'cinque-hyper',
  insane: 'torus-helix',
});

function round2(n) {
  return Math.round(n * 100) / 100;
}

export function getDifficultyConfig(levelOrId = DEFAULT_DIFFICULTY) {
  const info = describeDifficulty(levelOrId);
  const id = info.id;

  return Object.freeze({
    ...info,
    preset: pickDifficultyTier(PRESET_TIERS, id) || 'sub-trefoil',
    c: round2(interpolateDifficulty(1.35, 1.0, 0.72, id)),
    tunnelRadius: round2(interpolateDifficulty(3.4, 2.6, 1.85, id)),
    maxSafeG: round2(interpolateDifficulty(6.5, 4.5, 3.1, id)),
    targetCausalScore: round2(interpolateDifficulty(0.55, 0.75, 0.9, id)),
    relaxSteps: Math.round(interpolateDifficulty(40, 55, 70, id)),
  });
}
