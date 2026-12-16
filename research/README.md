# Cognify psychometric calibration workflow

This workflow is for research calibration, not for generating IQ scores.

## Important measurement distinction

The website contains 72 **paradigm generators**, not necessarily 72 fixed, identical items. Each generator can produce changing stimuli. The research collector therefore records:

- `item_family_id`: the paradigm generator (for example, `p12`)
- `item_template_id`: versioned generator-template classification (including difficulty-defined subtypes where the generator changes task structure)
- `item_variant_id`: SHA-256 fingerprint of the generated question object, excluding ephemeral IDs and adaptive context theta
- correctness and response time
- assessment length, domain, and scoring version

Raw stimuli, selected answers, answer keys, names, email addresses, and user IDs are not written to the research-response table. The fingerprint is an identifier, not a substitute for reviewing whether generated variants are psychometrically equivalent. Template IDs describe generator structure; they do not prove that randomized instances within a template have equal difficulty or are psychometrically interchangeable.

**Do not calibrate all variants as one item merely because they share a paradigm family.** Family-level summaries are descriptive only until equivalence has been demonstrated.

## Data collection

1. Deploy the latest GitHub Pages commit.
2. Participants must be signed in and explicitly opt in using the research checkbox on the launch screen.
3. Only completed standard Quick (16-item) and Full (32-item) sessions are eligible. Domain drills and incomplete sessions are excluded.
4. The current public result is version `cognify-72-v3`: percentage of correct answers, rounded to the nearest whole percent. It is a descriptive accuracy measure, not an ability estimate or IQ score.
5. Compare runs within the same session length where possible. Different forms contain different questions and are not equated; even equal accuracy does not establish equal underlying ability.
6. Participants can take the assessment without opting in.
7. Research data is stored separately from personal score history. The research table has no participant-facing SELECT policy.

Do not recruit minors into this research workflow. Before public research recruitment, obtain appropriate ethics/privacy review and publish a clear research notice and retention policy.

## Generated-item repeatability audit

Run the automated generator audit with:

```bash
node research/audit_generator_variants.js "CogniMetric 72 Neuro-Visual, Verbal & Auditory Suite.html"
```

It samples every paradigm at two adaptive difficulty settings and normalizes shuffled option order, correct-answer index, and temporary SVG IDs before fingerprinting. In the current 60-samples-per-setting audit, 45 paradigms produced one repeatable fingerprint across both settings, while 27 produced multiple generated variants:

`p1, p2, p3, p4, p5, p7, p8, p10, p11, p12, p15, p17, p19, p20, p21, p27, p28, p32, p41, p42, p55, p57, p64, p65, p66, p69, p71`.

This is a generator-repeatability diagnostic, not evidence that the 45 repeatable paradigms are valid, reliable, equally difficult, or interchangeable. The generator now assigns explicit template IDs to all 72 paradigms, splitting meaningful structural branches such as sequence length, voxel layer count, gear count, syllogism form, verbal analogy relation, pitch contour, and frequency difference. The audit verifies every generated question receives a versioned template ID. The 27 variable paradigms still require empirical study of within-template difficulty variation; template grouping is exploratory, not an equivalence claim. The audit never exports raw stimuli or answer keys.

## Export response data

Run this query in the Supabase SQL editor using an appropriately privileged research-operator account. Export the result as CSV and keep the export access-controlled.

```sql
select
  attempt_id::text,
  item_family_id,
  item_template_id,
  item_variant_id,
  is_correct,
  response_time_ms
from public.cognify_research_responses
where scoring_version = 'cognify-72-v3'
order by attempt_id, item_order;
```

Do not publish the export or commit participant-level rows to GitHub. The attempt ID is a pseudonymous join key and must be treated as sensitive research data.

## Run the pilot 2PL calibration

Requirements: Python 3.10+, numpy, pandas, scipy.

```bash
python -m pip install numpy pandas scipy
python research/calibrate_2pl.py opted-in-responses.csv --output-prefix build/cognify-exact --group-by variant
python research/calibrate_2pl.py opted-in-responses.csv --output-prefix build/cognify-family-exploratory --group-by family
python research/calibrate_2pl.py opted-in-responses.csv --output-prefix build/cognify-template-exploratory --group-by template
```

The script has three analysis modes:

- `--group-by variant` (default): strict exact-generated-variant analysis. This is the only mode that can produce candidate variant parameters, and it may leave most variants under-sampled.
- `--group-by family`: exploratory family-level analysis that pools generated variants only to test whether a paradigm family shows a usable response pattern. It is explicitly labelled `exploratory_family_only_not_production`; its estimates must never be loaded into the live scoring engine.
- `--group-by template`: exploratory template-level analysis that pools generated instances only when they share an explicit, versioned generator-template ID. It is labelled `exploratory_template_only_not_production`; its estimates must never be loaded into the live scoring engine.

The script also produces descriptive paradigm-family summaries separately from item-level diagnostics. Historical rows without a template ID are excluded from template-mode analysis.
- Fits a 2-parameter logistic model using marginal maximum likelihood with EM and a standard-normal ability prior.
- Keeps exact generated variants separate.
- Requires at least 200 responses per analysis group and at least 20 correct and 20 incorrect responses.
- Constrains discrimination to 0.2–3.0 and difficulty to -4–4 during pilot fitting.
- Exports a diagnostics CSV and parameter JSON.
- Marks non-converged fits for review rather than treating them as approved parameters.

The 200-response threshold is a conservative pilot gate, not proof of adequate calibration. Family- and template-level fits are exploratory only; do not use those parameters for production scoring. Even within one template, randomized stimulus parameters may affect difficulty. More observations may be needed, especially for stable discrimination estimates. The fitted parameters must be independently reviewed, replicated, and tested for local dependence, differential item functioning, generator-version effects, and parameter drift before use in scoring.

## Within-template empirical difficulty diagnostics

After collecting opted-in rows, run:

```bash
python research/within_template_diagnostics.py opted-in-responses.csv --output-prefix build/cognify-within-template
```

This creates two descriptive CSVs:
- `*-difficulty-bands.csv`: response count, unique attempts, accuracy with a Wilson 95% interval, median/p90 response time, and mean recorded generator difficulty for each template × generator-difficulty band.
- `*-template-summary.csv`: the same overall accuracy/latency summaries plus the observed range and number of distinct generator-difficulty settings within each template.

The export includes `adaptive_context_theta`, which in the current collector is the generator's recorded difficulty input (`q.difficulty`), **not** a calibrated participant ability estimate. The bands are fixed descriptive buckets (≤ -0.5, (-0.5, 0], (0, 0.5], > 0.5); they are not validated difficulty levels. These summaries can reveal sparse coverage, large observed accuracy differences, and response-time patterns worth investigating. They cannot isolate item difficulty from participant ability, adaptive assignment, repeated observations, or form composition; they do not establish causality, item equivalence, reliability, or validity. Never feed these outputs into live scoring or interpret them as IQ evidence. Do not publish participant-level exports.

## What this does not establish

- No population norms, percentiles, or IQ conversion.
- No validated age-specific norms.
- No proof that a paradigm measures a particular cognitive construct.
- No evidence that generated variants within one family are interchangeable.
- No automatic activation of fitted parameters in the public assessment.

The production assessment must not convert raw accuracy into an IQ score. The public result remains a descriptive percentage until item calibration, form equating, reliability and validity studies, and appropriate population norming have been completed.
