# CP1428 — Actual source-conditioned dusk diagnostic

The CP1424 daylight scene remained immutable. A separate dusk control used source-observed sky color and estimated ambient strength; this is not surveyed lighting or the previously delivered dusk frame. Two source-qualified physical mapped façades passed 192/192 independent native first-hit probes. Six existing face surfaces received camera-only, depth-correlated observed appearance, without altering geometry or non-camera surface shaders between A/B.

One independently held full-photo camera was rendered at 1000×600 with 24 Cycles samples, seed 0, identical pose, lighting, geometry and original walking animation. Baseline and candidate completed in 86.97 and 98.60 seconds respectively.

| Frozen region | Pixels | Baseline RGB MAE | Candidate RGB MAE | Reduction |
|---|---:|---:|---:|---:|
| IFC South | 1560 | .344353 | .032388 | 90.59% |
| Pale mapped façade | 818 | .407509 | .029648 | 92.72% |
| Sky | 224980 | .0100443 | .0100442 | negligible |

Outside the planned scope, mean absolute A/B difference was .000153 and fraction exceeding .025 was .00000514, below the fixed .004/.005 gates. Exact before/after geometry identity and all audit fields agreed except mode and number of patched faces (0/6). Private raw actual images, source masks, scene and audit remain owner-only.

**Rejected; no selection.** Strong local RGB improvement does not compensate for conspicuous rectangular brightness boundaries and visibly pasted-on patches. The broader skyline remains artificially dark and lacks continuous real glass, base, and material detail. The second whole held photograph passed the source-only gates but was intentionally not rendered after this visual rejection. No claim of two-view actual validation, walk validation, or photorealism. The next candidate must address continuous world-space face appearance from independent corroborated source coverage, not patch-shaped brightening. Do not tune against the evaluated held views. Preserve the original CP1424 day and existing default.
