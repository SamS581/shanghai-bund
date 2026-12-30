# CP1342 — actual direct dusk appearance on existing mapped historic No.14 facade

The [municipal source](https://www.shanghai.gov.cn/nw4411/20250414/417509f2bc7c4c578bf3b013139272bb.html) identifies No.14 Bund as the trade-union building, consistent with the exact Overture/OSM named footprint. Actual native inspection confirmed an existing detailed historic building with physical crown, window relief, entrance and prior day/night/front-clean plus inferred dusk atlas. There is no reason to duplicate or replace it. Representative physical west sightlines are mostly occluded by retained foliage. Five static source landmark triangulations trained on eight photos all pass three independent held photographs (normalized median 0.66–3.92 px); native nearest-vertex proxy errors do not justify geometry changes or exact surface accuracy claims.

Exact indexed native shader coordinate mapping and all retained detailed front geometry were examined. Direct actual dusk appearance uses the same native world-position mapping and full front/crown geometry; depth self-occlusion, eroded static building source semantics, at least three training views and ≥70% clean source agreement with 0.075 mean RGB tolerance. Training preview showed pale sky fragments near imperfect roof geometry; before held color evaluation, conservatively excluded 0.9 m exterior outline band (and bright sky-like upper colors). Result: 119,082 strict texels (48.2% of native frontal texture pixels at 480×670), no transient source texture intentionally included.

| Whole held source | Same-support comparisons | Prior inferred atlas MAE | Direct source MAE |
|---|---:|---:|---:|
| q85 | 98,101 | 0.05553 | 0.02179 |
| q92 | 108,214 | 0.05824 | 0.02565 |
| q95 | 105,777 | 0.06505 | 0.03606 |

Pooled 312,092 comparisons, error 0.05969→0.02797 (53.15% lower); each held image and each supported stone/trim/glazing category improves. About 6,980 additional strict texels per view have no old alpha coverage. This is source appearance comparison against exact prior inferred atlas, not actual rendered improvement or physical albedo. No scene, lighting, geometry, day, or night edits yet. Only a camera-ray gated dusk layer can be tested in the actual matched and translated renders. Prior integrated scene unchanged; source derivative/proof archived privately.
