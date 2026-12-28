# Checkpoint 1125 — real nighttime facade appearance tests

Four actual physical renders at two approximately calibrated reference positions passed. One source was used to transfer 2,266 strictly ray-visible upper-facade pixels; the other was withheld from appearance transfer. These images share almost the same capture location, so this is not an independent spatial baseline. The physical scene geometry is unchanged, and the lens distortion correction is a render comparison only, not a photo backdrop.

The fixed held-out north skyline ROI RGB MAE improved as follows:

| Region | Before | Source-supported candidate |
| --- | ---: | ---: |
| White Magnolia | 0.2785 | 0.2242 |
| Rear northern tower | 0.2763 | 0.1880 |
| Front northern tower | 0.4810 | 0.3510 |
| Pearl upper sphere region | 0.1792 | 0.1686 |
| Pearl shaft region | 0.0750 | 0.0738 |

Each of the five training source regions also improved. The facade material transfer retains old rendering where unsupported; the Pearl appearance uses observed static light color families and bands rather than a precise animated light replay. The actual night view is still too dark in much of the city and overbright in a local pavement pool. The source reference has more even illumination and far more crowd activity. The candidate is not yet a selected night scene; stronger landmark color and local contrast tests are in progress. Actual translated walk views will be required before selection.

Source photographs remain in private licensed records, including original attribution and CC BY-SA 4.0. No user photographs or private camera data are published here.
