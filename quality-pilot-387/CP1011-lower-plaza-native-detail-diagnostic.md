# CP1011 — identify the actually visible lower-plaza materials

A native texture tiling trial remapped 2,151 existing faces of the older 1,090 × 314 photographic paving atlas to ten tiles at most 512 pixels, retaining all geometry and original UV maps. The main 2,119-face mesh was fully remapped; five problematic faces in another mesh retained their original material. A stair mesh with a missing named source UV was deliberately excluded.

Both actual calibrated reserve renders were **pixel-identical** to the prior scene (64: 142,800 pixels; 66: 119,600 pixels). Color and local detail metrics are unchanged. The trial is rejected and is not a visual improvement.

A new actual scene ray audit of 2,600 fixed neutral source-region samples per view identifies the real visible layers. At reserve64, most relevant samples hit the newer lower-plaza observed/PBR hybrid (1,025) or corrected physical curb extension (787); at reserve66 the corresponding counts are 1,740 and 636. The older paving layer is not the primary visible surface here. This directs the next detail-preservation test to the actually rendered scan/PBR material maps rather than spending more time on an ineffective atlas. The exact rejected trial was stored privately; the selected scene remains unchanged.
