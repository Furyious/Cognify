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
  if (typeof value === "string") return value.replace(/\bp(\d+)-\d+/g, "p$1-UID");
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value && typeof value === "object") {
    const out = Object.keys(value).filter(key => key !== "uid" && key !== "difficulty").sort()
      .reduce((result, key) => {
        result[key] = canonicalize(value[key]);
        return result;
      }, {});
    if (Array.isArray(value.options) && Number.isInteger(value.answer) &&
        value.answer >= 0 && value.answer < value.options.length) {
      const normalizedOptions = value.options.map(canonicalize);
      out.options = normalizedOptions.slice().sort((a, b) =>
        JSON.stringify(a).localeCompare(JSON.stringify(b)));
      const correctOption = JSON.stringify(normalizedOptions[value.answer]);
      out.answer = out.options.findIndex(option => JSON.stringify(option) === correctOption);
    }
    return out;
  }
  return value;
}

// Guard against the two fingerprinting failure modes: option shuffle and temporary SVG IDs.
const fingerprintProbe = engine.generateById(1, 0.25);
const shuffledProbe = structuredClone(fingerprintProbe);
if (Array.isArray(shuffledProbe.options) && Number.isInteger(shuffledProbe.answer)) {
  shuffledProbe.options = shuffledProbe.options.slice().reverse();
  shuffledProbe.answer = shuffledProbe.options.length - 1 - shuffledProbe.answer;
}
function replaceTemporaryIds(value) {
  if (typeof value === "string") return value.replace(/\bp(\d+)-\d+/g, "p$1-987654321");
  if (Array.isArray(value)) return value.map(replaceTemporaryIds);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, replaceTemporaryIds(item)]));
  }
  return value;
}
const idChangedProbe = replaceTemporaryIds(shuffledProbe);
if (JSON.stringify(canonicalize(fingerprintProbe)) !== JSON.stringify(canonicalize(idChangedProbe))) {
  throw new Error("Fingerprint normalization failed for shuffled options or temporary SVG IDs.");
}

const samplesPerLevel = 60;
const levels = [0.25, 0.75];
const report = registry.map(meta => {
  const perLevel = {};
  const all = new Set();
  const templateIds = new Set();
  for (const level of levels) {
    const fingerprints = new Set();
    for (let i = 0; i < samplesPerLevel; i++) {
      const question = engine.generateById(meta.pid, level);
      if (!question || question.pid !== meta.pid) {
        throw new Error("Generator returned an invalid question for paradigm " + meta.pid);
      }
      if (typeof question.item_template_id !== "string" ||
          !new RegExp("^p" + meta.pid + "_[a-z0-9_]+_v1$").test(question.item_template_id)) {
        throw new Error("Missing or invalid item template classification for paradigm " + meta.pid);
      }
      templateIds.add(question.item_template_id);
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
    template_ids: [...templateIds].sort(),
    template_count: templateIds.size,
    exact_repeatable_at_both_levels: perLevel["0.25"] === 1 && perLevel["0.75"] === 1
  };
});

const dynamic = report.filter(x => x.unique_variants_across_levels > 1).length;
const stable = report.length - dynamic;
const templateCount = new Set(report.flatMap(x => x.template_ids)).size;
console.log(JSON.stringify({
  audit: "cognify-generator-variant-audit-v1",
  paradigm_count: report.length,
  samples_per_paradigm: samplesPerLevel * levels.length,
  stable_across_sampled_runs: stable,
  variable_across_sampled_runs: dynamic,
  distinct_template_ids: templateCount,
  warning: "Repeatability in this synthetic audit does not prove psychometric equivalence or validate item parameters.",
  paradigms: report
}, null, 2));
