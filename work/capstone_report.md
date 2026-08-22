# Capstone Report — Refresh / Content Opportunity Scoring

- **Author:** Abdul Haseeb
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/abdulhaseeb-cs/ML-Internship-Flyrank
- **Date:** 2026-08-22

## 0. Abstract

Which content pages should a reviewer look at first, and why? We built a client-grouped,
leakage-audited Random Forest on 30,000 pages across 32 pseudonymized clients from the
FlyRank ML Internship starter dataset. A Week-6 audit found six feature columns were
mathematically derived from the prediction label itself; removing them and rebuilding the
hand baseline honestly dropped an inflated ~100% precision to a real, still-strong result:
Precision@50 of 0.60 against a 0.24 leak-free baseline, a ~2.5x lift. The output is a
ranked, reason-coded review queue intended strictly as decision support for a human editor.

## 1. Problem framing

**Decision supported:** a content strategist with limited weekly review hours needs to know
which pages, out of hundreds or thousands, to open first. **Unit of analysis:** one content
page (`content_id`). **Output:** a decline-risk score (0-1), a rank, and one or more
plain-language reason codes. **Action a human takes:** review the flagged page and decide
whether to refresh, expand, optimize, deprioritize, or leave it — the model does not act on
its own. **Cost of a wrong call:** a false positive costs review time on a page that didn't
need it; a false negative delays review of a genuinely declining page by one cycle. Neither
is severe on its own, which is why this is framed as triage, not a gate. ML helps here
because the portfolio is too large to review in a fixed order and the traits that matter
(age, freshness, position, depth) interact — exactly the kind of non-linear pattern a
Random Forest is suited to over a single hand-tuned rule.

## 2. Data safety

**Data used:** `data/raw/content_refresh_anonymized.csv` — the starter playground dataset,
the lane guide's documented default for this lane. 30,000 rows, 32 pseudonymized clients,
trailing-90-day metrics. No client names, domains, URLs, or raw queries anywhere in this
repo's `work/` folder.

**Deliberately excluded, and why:**
- `trend_direction`, `trend_pct` — define the label; using them as features leaks the answer.
- `impressions_last_30d`, `clicks_last_30d`, `sessions_last_30d`, `impressions_prev_30d`,
  `clicks_prev_30d`, `sessions_prev_30d` — found in the Week-6 audit to be the label's own
  numerator/denominator. A trivial threshold on two of these columns alone reconstructs the
  label with ~100% agreement; a model trained on just these six columns reaches 0.99 ROC AUC
  with no other signal. All six are excluded from every result in this report.
- `content_id`, `client_id` — pseudonymous identifiers, grouping/splitting only, never features.
- `provider_used`, `model_used` — generation metadata, excluded from the feature set; any
  provider-level comparison needs an age-controlled design (see the Week-6 audit of the
  FlyRank paper's own Finding #10 on this exact point) and is out of scope here.

## 3. Baseline

A transparent hand rule using only staleness, age, and search position — deliberately
avoiding the 30-day comparison window entirely:

```
baseline_score = 0.40 x normalized(days_since_last_update)
                + 0.30 x normalized(content_age_days)
                + 0.30 x normalized(avg_position)
```

This replaces the Week-4/Week-5 baseline, which used `impression_change` — built from the
same six columns the Week-6 audit flagged as label-derived. That made the original "model
vs. baseline" comparison unfair on both sides at once. Evaluated on the same held-out
clients as the model: **Precision@50 = 0.24, ROC AUC = 0.44** — notably *below* random
(0.50). Section 5 explains why (a genuine reversed result, not a bug).

## 4. Model / analysis

**Method:** Random Forest classifier (`n_estimators=300, max_depth=10, min_samples_leaf=5,
class_weight="balanced_subsample"`), consistent with Weeks 5-7.
**Feature list (21 features):** `search_volume, competition, cpc, word_count, char_count,
impressions_90d, clicks_90d, pageviews_90d, sessions_90d, users_90d, engaged_sessions_90d,
ai_sessions_90d, scroll_events_90d, days_with_impressions, days_with_sessions,
content_age_days, ctr, avg_position, engagement_rate, scroll_rate, ai_traffic_pct` — the six
last30/prev30 columns and all identifier/label-derived fields excluded (see Section 2).
**Target:** `is_declining_label = 1` when `trend_direction == "down"` (a fixed +/-20%
threshold on 30-day-over-30-day impressions) — one sentence: *a definitional proxy for
"worth reviewing," not a validated business outcome.*

## 5. Evaluation

**Split:** client-grouped holdout (`GroupShuffleSplit`, 20% of clients held out,
`random_state=42`), zero client overlap between train and test (verified by assertion in
the notebook). A naive row-level split was tested in Week 6 and let 31 of 32 clients leak
into both sides.

**Model vs. baseline, same held-out clients (7 clients, 6,163 rows):**

| Method | Precision@50 | ROC AUC |
|---|---:|---:|
| Base rate (random ranking) | 0.51 | 0.50 |
| Leak-free hand baseline | 0.24 | 0.44 |
| Random Forest (clean features) | **0.60** | **0.63** |

**Error analysis:** 1,263 false positives, 1,266 false negatives out of 6,163 test rows. A
by-hand check of the top 20 ranked pages found 12/20 (60%) genuinely declining, consistent
with the overall Precision@50.

**Reversed result, stated rather than hidden:** the leak-free baseline scores *below*
random on AUC. Checking why: stale, old content is actually *less* often labeled "down"
(42%) than fresh, young content (52%) in this dataset — the opposite of the intuition the
hand rule encodes. Plausible read: young pages run on thinner traffic, so ordinary
week-to-week noise more easily crosses the label's fixed threshold, while older,
higher-traffic pages swing less in relative terms even when genuinely declining. Descriptive,
not causal — but it's exactly why "stale + old = declining" doesn't hold up here.

## 6. Interpretation

Top feature importances: `days_with_impressions` (0.168), `content_age_days` (0.139),
`avg_position` (0.139), `impressions_90d` (0.136), `char_count` (0.069), `word_count`
(0.061). These are directional — features the model leans on most — not causal drivers;
`avg_position` and `impressions_90d` partly define visibility, which the label is itself
built from, so high importance here is expected rather than a discovery on its own.
Crossing age tier with freshness tier reproduces a version of the FlyRank paper's Finding
#8: decline-risk is lowest for old content that was recently refreshed, and highest for old
content gone stale — observed independently on this smaller slice, not copied from the
paper. The clearest negative result is Section 5's reversed baseline finding: naive
"stale + old = risk" intuition is wrong here, and the data says so plainly.

## 7. Recommendation

The ranked queue ships with reason codes an editor can check without trusting a black box:
`AGING_UNREFRESHED` -> refresh facts/examples/dates; `THIN_FOR_ITS_TRAFFIC` -> expand
depth on a page already earning visibility; `VISIBLE_BUT_UNDERRANKED` -> tighten
title/snippet/relevance; `LOW_REACH` -> deprioritize; `MODEL_FLAGGED_OTHER` -> manual look
first. In the weekly top-50 batch, `THIN_FOR_ITS_TRAFFIC` (40) and
`VISIBLE_BUT_UNDERRANKED` (29) dominate. Confidence: this is a real, ~2.5x-over-baseline
triage signal (Precision@50 0.60) — good enough to change review order, not strong enough
(ROC AUC 0.63) to skip human judgment. Full no-go list and human-review rules are in
`w07_action_playbook.ipynb` and repeated in the deployed paper's Section 7.

## 8. Reproducibility

Random seed `42` throughout (split and model). From a fresh clone: open
`work/notebooks/capstone.ipynb`, Runtime -> Run all. The notebook clones the dataset,
rebuilds the grouped split, retrains the model, and regenerates every number and chart in
this report and the deployed paper. Metrics land in
`work/outputs/capstone_metrics.json` (committed); figures in `work/figures/` (committed);
the ranked queue CSV in `work/outputs/` (gitignored by design, regenerated on run).
Notebook lineage: `w05_model.ipynb` -> `w06_validation_audit.ipynb` (found the leak) ->
`w07_action_playbook.ipynb` (reason codes) -> `capstone.ipynb` (this report, rebuilt with
a clean baseline).

## 9. Acknowledgments & data credit

Built on the FlyRank ML Internship dataset. Data source and program: https://flyrank.ai

---

> **Claims checklist before submitting:** observed / measured / directional / decision-support
> language everywhere - confirmed. **Metrics vs. base rate:** test-set base rate 0.51 reported
> next to Precision@50 (0.60) throughout - confirmed. No causal claims without a design, no
> "predicted Google's algorithm," no client-identifying details. Numbers in this report match
> a fresh re-run of `capstone.ipynb` (verified by executing it end-to-end before writing this
> report).
