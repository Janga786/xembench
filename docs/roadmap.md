# Roadmap

## Phase A — pipeline (macOS) — ✅ completed (v0.1)

Six ManiSkill3 envs across both embodiments, canonical 21-dim action
interface + adapters, language stack with leak-proof splits, HDF5 demo
pipeline, BC trainer, CleanRL PPO (expert + fine-tune), eval matrix with
zero-shot transfer, `make smoke` green end to end.

## Phase A.5 — hardening & docs (macOS) — ✅ completed (v0.2, tag `v0.2-phase-a5`)

Full docs set (architecture, canonical space, tasks, language, metrics,
configs, Phase B runbook), config presets, failure taxonomy + per-episode
records + analysis CLIs, 80 tests, CI, example toy reports (banner-labeled).

## Phase A.6 — artifact packaging (macOS) — ✅ completed (v0.3, tag `v0.3-phase-a6`)

`xembench.artifacts`: build_pack CLI (metrics, figures, manifest with
git/env provenance, config snapshots, video index, project-page assets,
checksums), episode schema v2, video index v2 with demo planning,
report skeleton + results-writing guide. 115 tests.

## Phase B — training & evaluation (Linux / RTX 5090) — ✅ completed 2026-07-09

Executed end-to-end: 1,202 benchmark demos (+11.6k scaling set), 2 G1 PPO
experts, 18 BC + 9 chunked-BC + arm-study policies, 73-cell eval matrix at
corrected horizons, flywheel round 1, and the precision-manipulation
intervention study. Numbers, findings, and reproduction:
[reports/phase_b_campaign_report.md](../reports/phase_b_campaign_report.md).
Original plan below, kept for the record.

Follow `docs/phase_b_commands.md` steps 1–15 in order. Exact TODOs:

- [ ] **mplib collection shakedown** — `xembench.experts.motion_plan_arm`
      has never executed (mplib is Linux-only); validate at 5 episodes
      before 200 (runbook step 5)
- [ ] **G1 expert ≥70% gate** on `apple_bowl_g1` before any demo
      collection (step 9 — the schedule-risk item)
- [ ] **`G1_HAND_OPEN_SIGNS` verification** — hand-joint open/close signs
      in `constants.py` are assumed +1=open, unverified; check empirically
      if grasping underperforms
- [ ] **richer failure labels in the runner** — assign
      wrong_object_selected / reach / grasp / dropped / placement from env
      info flags (`TODO(Janga)` in `xembench/analysis/taxonomy.py`)
- [ ] **video-recording hook** in `xembench.scripts.evaluate`
      (`docs/demo_video_plan.md` TODO) so failure montages replay exact
      `episode_seed`s
- [ ] **BC/PPO full eval matrix** — 3 seeds, all cells
      (`configs/presets/full_eval_matrix.yaml`, step 13)
- [ ] **artifact pack from real results** — runbook step 14
      (`make artifact-pack-help`); first non-synthetic pack
- [ ] **diffusion policy — STRETCH, only after core results**
      (`models/diffusion_policy.py` stub; do not start before B5 is done)

## Phase C — report, videos, portfolio release

- Results section from the real artifact pack
  (`reports/templates/report_skeleton.md` +
  `docs/how_to_write_results_section.md`)
- Four demo videos per `docs/demo_video_plan.md`
- Project page from `project_page_assets/` (docs/project_page.md scaffold)
- Repo visibility decision + release tag with real numbers

## Phase D — stretch goals (unordered, all optional)

Camera ablation on the G1 (matched third-person vs egocentric) ·
IK/EE-space canonical variant · morphology-conditioned policies ·
additional embodiments via the adapter seam (Isaac Lab / LeRobot / real
hardware — design notes only today) · LLM-scale paraphrase splits ·
multi-seed variance study.

## Phase E — Physical AI Data Flywheel

Failure-driven data collection built on the benchmark
([physical_ai_data_flywheel.md](physical_ai_data_flywheel.md)).

**E.1 — Mac foundation — ✅ completed.** `xembench.flywheel`: typed
dataset/provenance schemas, dataset index (eval-CSV + demo-HDF5 loaders),
deterministic validation layer with quality scoring (wraps the existing H5
validator), failure→candidate rule engine, five budgeted selection
strategies, dataset/model cards, round comparison
(improvement-per-demonstration), Linux command planning (generated, never
executed), deterministic toy round, flywheel artifact packs on the
existing synthetic rails. `make flywheel-mac-check` green; toy data only —
**no flywheel results exist**.

**E.2 — first real round (Linux) — ✅ completed 2026-07-09**
(see [reports/phase_b_campaign_report.md](../reports/phase_b_campaign_report.md) §4):

- [x] round-0 dataset indexed (7,752 records) + deep-validated, zero
      critical findings
- [x] 180 candidates from 6,155 real eval failures;
      failure_targeted (pick 20 / stack 20 / apple 10) vs random arms at an
      equal 50-episode budget
- [x] both arms collected with round-0 generators (baseline files
      protected), validated before training; 9 arm-isolated BC retrains
- [x] full 6-task matrix per arm; per-cell comparison vs round 0 —
      **invalid**: most of the added demonstrations were copies of round-0 ones
      ([README](../README.md#data-selection-round-1-is-invalid)). Overall
      Δ +0.11 / −0.28 pts; seed-matched comparison established as the standard
      after pooled-vs-single-seed produced ±5–9 pt phantom swings
- [x] first non-synthetic flywheel pack
      (`artifacts/releases/flywheel_round1`) with filled per-arm model
      cards
- [ ] noisy / filtered second-pass arms
      ([flywheel_experiments.md](flywheel_experiments.md)) — deferred to
      round 2 along with: larger budgets, targeting the improvable
      mid-range tasks (transport, push_t), and pairing data addition with
      a compounding-error intervention

**E.3 — later** — richer failure labels feeding sharper targeting (needs
the Phase B runner instrumentation above), learned acquisition baselines,
VLA-scale dataset export (explicitly out of scope today).
