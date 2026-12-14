# LCK Win Predictor

**Position-Additive Neural Match Predictor, Live Roster Simulator, and Lightweight NumPy Inference Service**

LCK Win Predictor is a full-stack machine learning service (Next.js 16 + FastAPI + Supabase) that predicts BO3/BO5 series outcomes for League of Legends Champions Korea (LCK) matches and lets users swap starting vs. substitute players per lane to inspect live probability shifts. Research and training run in PyTorch; production serving exports frozen weights into a pure-NumPy runtime (`2.4e-7` numerical parity) with zero PyTorch dependency.

> **Headline Metrics:** **63.44%** series accuracy (**118/186**, Log Loss **0.6754**, AUC **0.6484**) on 2026 retrospective LCK evaluation vs. **50.54%** baseline · **213** parameters per model × 3 seeds · **2.4e-7** PyTorch-to-NumPy export parity · **31/31** backend unit tests passing.

---

## System Architecture

```mermaid
flowchart LR
    Browser["Next.js 16 Frontend (/match/[id], /simulate)"] -->|"/api/* Same-Origin Proxy"| API["FastAPI Backend (backend/app/main.py)"]
    API -->|"Live Main/Sub Roster Lookup"| Supa["Supabase PostgreSQL (players, schedule)"]
    API -->|"Pure-NumPy Inference (No PyTorch)"| Runtime["PlayerRuntime (player_runtime.py)"]
    Runtime -->|"SHA-256 Verified Artifacts"| Artifacts["model.json + players.json (157 players)"]
    API -.->|"Optional X-Publish-Key Immutable Audit"| SQLite["SQLite WAL (predictions.sqlite3)"]
    Train["Offline Research (PyTorch + Oracle's Elixir)"] -->|"export_player_a.py (Parity <= 1e-6)"| Artifacts
```

- **Serving Layer (`backend/app/`)**: Loads SHA-256-verified `model.json` and `players.json` into memory on startup, runs a cold-start symmetry sanity check (`0.5` on zero features), enforces temporal leakage checks (`observed_at <= now`, `last_game_at < now`), and joins live Supabase `public.players` (`Main`/`sub`) rosters on `/predict/rosters` and `/predict/predict`.
- **Training & Audit Separation (`backend/training/`, `notebook/experiments/`)**: Experiments 07–14 evaluate architectures, league pooling, and feature subsets. Experiment 10 (`position_additive`) is the deployed reference; the weekly GitHub Actions workflow audits legacy team-level candidates without auto-promoting player models.
- **Immutable Snapshot Store (`backend/app/services/snapshots.py`)**: Optional SQLite WAL append-only store protected by `BEFORE UPDATE`/`BEFORE DELETE` abort triggers and constant-time `hmac.compare_digest` publishing auth (`X-Publish-Key`).

---

## Benchmarks & Model Evaluation

Trained on **2025 LCK (555 sets / 209 series)** with 3-seed probability ensembling (`[42, 43, 44]`). Evaluated retrospectively on **2026 LCK (497 sets / 186 series, `2026-01-14` to `2026-09-12`)**.

> **Evaluation Caveat:** The 2026 LCK window was repeatedly inspected across Experiments 08–14 and is therefore a retrospective audit rather than an untouched holdout test set.

| Model / Experiment | Architecture & Scope | Parameters / Seed | 2026 Series Accuracy | AUC | Log Loss | Brier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Player A (Deployed, Exp 10)** | **Shared `13→8→4` encoder + 5 role heads `4→2→1`** (2025 LCK) | **213** | **63.44% (118/186)** | **0.6484** | **0.6754** | **0.2412** |
| Player C (`upper_lower`, Exp 09/10) | Upper (`top,jng,mid`) + Lower (`bot,sup,jng`) `12→2` → `4→4→1` | 225 | 61.83% (115/186) | 0.6582 | 0.6757 | — |
| Player B (`cross_position`, Exp 09/10) | Flattened 5-role `20→4→1` team head | 237 | 56.99% (106/186) | 0.6438 | 0.6755 | — |
| Exp 11 Multi-League Pool | 44 leagues (`8,859` sets, excl. LPL) — Track A | 213 | 60.22% (112/186) | — | 0.6733 | — |
| Exp 13 Multi-Year Reduced | 2023–2025 LCK (`1,524` sets, 12 features without XP@15) | — | 61.83% (115/186) | — | 0.6776 | — |
| Exp 08 Team MLP | 2-input team MLP (`strong_lead15_rate + is_bo5`) | — | 58.60% (109/186) | 0.6360 | 0.6886 | 0.2477 |
| Baseline (`2025_set_winrate`) | Historical 2025 team win rate | — | 50.54% (94/186) | — | 0.6939 | — |
| Baseline (`always_50`) | Constant `p = 0.50` | 0 | 49.46% (92/186) | — | 0.6931 | — |

- **Set-Level Accuracy (Player A):** `59.15%` (`294/497` sets), AUC `0.6206`, Log Loss `0.6829`.
- **Export Parity & Serving Health:** Portable JSON runtime matches PyTorch research predictions within **`2.4e-7`** (`atol=1e-6`).
- **Verification:** `31/31` backend unit tests (`backend/tests/`) passing locally (serving immutability, temporal guards, DB roster swaps/fail-closed 503s, feature & ablation pipelines).

---

## Design Decisions & Trade-offs

| Decision / Structure | Why Chosen | What Was Sacrificed (Explicit Trade-off) | Mitigation / Context |
| :--- | :--- | :--- | :--- |
| **Position-Additive Neural Architecture (`Player A`)** | Constraining team score to a sum of independent role heads (`13→8→4→2→1`) controls variance on a small `555`-set dataset and outperforms joint `cross_position` (`63.44%` vs `56.99%`). | Cannot model cross-lane synergy or jungle-mid interaction directly. | Verified against `upper_lower` and `cross_position` tracks before selecting Track A. |
| **Pure-NumPy Serving (`PlayerRuntime`) + JSON Artifacts** | Eliminates PyTorch (~hundreds of MB) from the production container (`serving-requirements.in` has 6 packages total) while preserving `2.4e-7` numerical parity. | No in-process model training or dynamic gradient updates in production. | `export_player_a.py` validates SHA-256 digests and exact parity against research CSVs before export. |
| **2025-Only LCK Training Set (`555` sets)** | Avoids cross-season patch/meta distribution shifts (e.g., 2023 DPM shifted `1.25 SD` vs 2025) and missing early-game stats in non-LCK leagues; adding 2023–24 or 44 leagues degraded 2026 `all13` accuracy (`118 → 110` and `118 → 112`). | Much smaller training sample size (`555` vs `1,524` or `8,859` sets). | 3-seed averaging, L1/L2-light `213`-param capacity, and role-median imputation stabilize generalization. |
| **Live Supabase Rosters + Static `players.json` Stats** | Roster swaps (`Main`/`sub`) in DB take effect immediately without redeployment, while rolling 5-game stats remain leakage-checked and checksummed. | Player feature updates require re-exporting and redeploying `players.json`; service fails closed (`503`) if DB is down or a team lacks 5 `Main` roles. | Separate `/health` (liveness) and `/ready` (artifact readiness) probes decouple container boot from DB availability. |
| **Symmetric Team Difference & i.i.d. Series Formula** | `score(team1) - score(team2)` guarantees side invariance (`P(A vs B) = 1 - P(B vs A)`), and `3p^2 - 2p^3` / `10p^3 - 15p^4 + 6p^5` cleanly converts set win probability to BO3/BO5. | Ignores Blue/Red side advantage, champion draft/ban-pick, and mid-series substitutions. | Explicit `uses_cl_history` UI flag discloses when a rookie lacks LCK history and falls back to their last 5 `LCKC` games. |

---

## Key Endpoints

- `GET /health` / `GET /ready` — Liveness probe and artifact + snapshot readiness check.
- `GET /predict/rosters` — Live DB `public.players` catalog annotated with feature availability and `history_league`.
- `POST /predict/predict` — Resolves `Main` lineups (with optional non-persisted `team1_roster` / `team2_roster` overrides) and returns BO3/BO5 win probabilities.
- `POST /predict/simulate` — Evaluates arbitrary 10-player lineups across any two teams (`saved: false`).
- `POST /predict/snapshots` / `GET /predict/snapshots/{series_id}/replay` — Optional `X-Publish-Key`-authenticated immutable snapshot publishing & independent replay.

---

## Quick Start & Verification

```bash
# Backend
uv sync --frozen
uv run uvicorn backend.app.main:app --reload --port 8000
# Configure SUPABASE_URL and SUPABASE_KEY on the backend only

# Frontend (same-origin /api proxy -> 127.0.0.1:8000 in dev)
cd frontend && npm ci && npm run dev

# Verification
uv run python -m unittest discover -s backend/tests
cd frontend && npm run lint && npm run build
```
