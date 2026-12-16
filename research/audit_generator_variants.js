#!/usr/bin/env node
"use strict";

// Audits how often the 72 generators reproduce identical question variants.
// No participant data or raw question content is written to disk or printed.
const fs = require("node:fs");
const crypto = require("node:crypto");

const htmlPath = process.argv[2] || "CogniMetric 72 Neuro-Visual, Verbal & Auditory Suite.html";
const html = fs.readFileSync(htmlPath, "utf8");
const start = html.indexOf("    const Paradigm54Engine = {");
const end = html.indexOf("\n    const app = {", start);
if (start < 0 || end < 0) throw new Error("Could not locate Paradigm54Engine in the assessment HTML.");

const declaration = html.slice(start, end).trim();
const engine = new Function(declaration + "\nreturn Paradigm54Engine;")();
const registry = engine.getRegistry();
if (registry.length !== 72 || new Set(registry.map(x => x.pid)).size !== 72) {
  throw new Error("Expected exactly 72 unique paradigm generators.");
}

function canonicalize(value) {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value && typeof value === "object") {
    return Object.keys(value).filter(key => key !== "uid" && key !== "difficulty").sort()
      .reduce((out, key) => {
        const normalized = canonicalize(value[key]);
        out[key] = key === "options" && Array.isArray(normalized)
          ? normalized.slice().sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)))
          : normalized;
        return out;
      }, {});
  }
  return value;
}

const samplesPerLevel = 60;
const levels = [0.25, 0.75];
const report = registry.map(meta => {
  const perLevel = {};
  const all = new Set();
  for (const level of levels) {
    const fingerprints = new Set();
    for (let i = 0; i < samplesPerLevel; i++) {
      const question = engine.generateById(meta.pid, level);
      if (!question || question.pid !== meta.pid) {
        throw new Error("Generator returned an invalid question for paradigm " + meta.pid);
      }
      const canonical = JSON.stringify(canonicalize(question));
      const hash = crypto.createHash("sha256").update(canonical).digest("hex");
      fingerprints.add(hash);
      all.add(hash);
    }
    perLevel[String(level)] = fingerprints.size;
  }
  return {
    paradigm_id: meta.pid,
    domain: meta.domain,
    samples_per_level: samplesPerLevel,
    unique_variants_low_difficulty: perLevel["0.25"],
    unique_variants_high_difficulty: perLevel["0.75"],
    unique_variants_across_levels: all.size,
    exact_repeatable_at_both_levels: perLevel["0.25"] === 1 && perLevel["0.75"] === 1
  };
});

const dynamic = report.filter(x => x.unique_variants_across_levels > 1).length;
const stable = report.length - dynamic;
console.log(JSON.stringify({
  audit: "cognify-generator-variant-audit-v1",
  paradigm_count: report.length,
  samples_per_paradigm: samplesPerLevel * levels.length,
  stable_across_sampled_runs: stable,
  variable_across_sampled_runs: dynamic,
  warning: "Repeatability in this synthetic audit does not prove psychometric equivalence or validate item parameters.",
  paradigms: report
}, null, 2));
