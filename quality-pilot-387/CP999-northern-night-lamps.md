# CP999 — northern night pavement lighting

The existing north promenade area lights were too dim relative to nearby source photographs. A local hypothesis changes the four modeled area-light energy values from 180 to 540, without changing the geometry, light locations, orientation, other lights, sky, or exposure. These are renderer energy parameters, **not measured fixture wattages**.

| View | Source median display luma | Prior | Revised | Reduction in absolute median difference |
|---|---:|---:|---:|---:|
| Fit A | 0.1885 | 0.0882 | 0.1389 | 50.6% |
| Fit B | 0.2467 | 0.1120 | 0.1840 | 53.4% |
| Reserved from local light fit | 0.1750 | 0.0880 | 0.1389 | 58.5% |

The region is a fixed lower central image rectangle. The camera poses use approximate geographic and angular fits; original exposure is unknown and pedestrians differ. The result is a useful broad-brightness comparison rather than calibrated photometry or pixel alignment. The reserved view was rerendered after applying the exact same light values to the latest upper-deck scene, with unchanged aggregate luma. The result makes the ground and shadows more readable, but the actual warm street illumination is still underrepresented, and foreground/crowd/texture quality remains incomplete.

The selected day and dusk scenes are unchanged. Byte-exact recovery of the night-only edit was verified from the prior selected scene. Original photos, location particulars, full scene assets and private comparison images remain outside the public repository.
