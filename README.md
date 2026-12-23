# CHAMP Satellite Modelling and Simulation (Simplified)

A cleaner, smaller, and easier-to-read version of the CHAMP neutral density, atmospheric drag, and orbital altitude decay codebase—preserving every feature from the original project without copying the large `champ_data/` archive.

## Key Changes

- **Effective cross-sectional area ($A_{\text{eff}}$)**: Implemented consistently across drag, orbital altitude decay, and parameter optimisation using:
  $$A_{\text{eff}}(\alpha) = C_x \cos\alpha + C_y \sin\alpha$$
  with `CHAMP_CX = 0.7425 m²`, `CHAMP_CY = 3.1203 m²`, and $\alpha = \operatorname{atan2}(|v_{\text{rel},y}|, v_{\text{rel},x})$.
  When SP3 orbit vectors are absent, it gracefully falls back to `Cx`.
- **Random non-42 seed**: `DEFAULT_SEED = 73819` in `champ/config.py`, reused in both the altitude SDE and `champ/diagnostics.py`.
- **Reduced redundancy & cleaner structure**:
  - Unified scalar + batch drag/area helpers in `champ/drag.py`.
  - `AltitudeForcing` dataclass and shared `_apply_oscillations` helper in `champ/altitude.py`.
  - `PeriodParameters` dataclass and shared `_multiply_factors` helper in `champ/density.py`.
  - Shared `_compute_error_stats` for density and drag in `champ/simulation.py`.
  - Shared `_coarse_to_fine_search` in `champ/optimisation.py`.
  - Shared `multi_line_chart` and `zero_rule` helpers in `champ/charts.py` (also fixing two minor pre-existing UI bugs).
  - Function-structured `explorer.py` with duplicate dead code removed.
- **No `champ_data/` duplication**: `DEFAULT_DATA_ROOT` automatically points to `../champ_data` if no local `champ_data/` exists.

## Run

From `champ_simplified/`:

```powershell
python main.py --no-ui
python -m streamlit run explorer.py
python -m champ.diagnostics
python -m unittest discover -s tests -v
```
