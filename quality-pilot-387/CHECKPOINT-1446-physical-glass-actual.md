# CP1445–1446 — Effective passive upper tower glass

Experimental diagnostic only. Main CP1424 and CP1444 optional orientation maintenance remain unchanged.

## Hypothesis and frozen validation
Architect source: Gensler, *Shanghai Tower Facade Design Process*, 2011 (https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf). Selected visible reflectance approximately 12%; not a calibrated angular optical measurement. A single existing opaque-exterior effective material approximates the absent inner enclosure rather than duplicating unsupported structure. F0=.12, inferred GGX roughness .12, Schlick weighting with complementary diffuse weight, existing UV color and atmosphere retained. No new emission, transmission, geometry or light. These are representative optical proxies, not measured calibrated reflectance or power. Seven original training observations qualified broad apparent display contrast; two whole-source observations were reserved. Exact native preflight preserved 120 source first hits, every geometry and UV invariant, all unrelated materials/world/lights; 15 passive nodes and exactly one original output-link replacement.

## Actual first independent holdout
Matched fixed source camera, 1000×600, 24 Cycles samples. Both actual renders completed. Audit differed only in mode, input scene digest, intended surface link and added-node count. The frozen core comprises 3,058 pixels.

| Gate | Result | Pass |
|---|---:|---|
| Core RGB MAE, ≥8% reduction | .095732 → .150529 (+57.24% error) | No |
| Luma quantile error, ≥10% reduction | +61.42% error | No |
| Sky A/B delta mean ≤.0001, strong fraction ≤.0005 | .0000165 / .000216 | Yes |
| Outside delta mean ≤.0015, strong fraction ≤.001 | .0000589 / 0 | Yes |
| Water outside delta mean ≤.002, strong fraction ≤.005 | .0004114 / 0 | Yes |
| Whole water MAE increase ≤.005 | +.0001993 | Yes |

Baseline core display luma p10/p50/p90 = .536/.546/.574, candidate .466/.474/.494, independent source .510/.631/.739. The candidate is visibly darker and flatter, lacking coherent naturally illuminated angular glass structure. Existing scene still appears synthetic and this is not a visual improvement. Exact source/actual evidence is preserved privately. Stop under frozen first-view gate: second reserved actual is not rendered; no threshold adjustment, no promotion, no main change. The broad material experiment suggests merely replacing a heavily image-emissive proxy with passive glass in the existing approximate lighting is insufficient. Future work needs better independently supported physical illumination/appearance or a different significant source-qualified scene feature, not another arbitrary intensity adjustment.
