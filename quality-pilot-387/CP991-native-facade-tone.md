# Checkpoint 991: preserve sharp facade detail while correcting source tone

Six native panoramic source cameras provided two historic front-facade crops. The training-only sparse stereo analysis found substantial architectural correspondence, but a proposed whole-plane movement of the first facade worsened both reserved-photo point-to-plane comparisons, and the second offered only a small independent benefit. Neither physical plane was moved.

Actual training-only photo projection into the existing wall UVs yielded corroborated observed texture regions. A direct blend visibly softened the detailed archival facade and misregistered individual windows, so that version was rejected rather than replacing sharp detail. A separate low-frequency tone adjustment uses the agreeing source colors while preserving the prior sharp texture, original dimensions and exact original pixels outside supported regions. This is a dusk appearance correction, not intrinsic albedo or a lighting solution. Geometry, other materials, day and night are unchanged.

Independent exact-source-camera upper facade comparisons at rows 52 and 53 determine whether the tone correction is selected. The historical building still differs in its precise architecture, window relief and surrounding foliage. The next geometry work should focus on source-supported individual roof, cornice and window landmarks rather than moving a whole approximate facade plane.

**Selection:** in all four independent upper-facade comparisons, encoded static-region RGB error improves: 3.8% and 3.7% on the first wall, 1.0% and 1.1% on the second. Highpass error changes are small (approximately +0.3–1.0%). This modest source-grounded tone adjustment is selected in dusk only; other two time modes and all geometry remain unchanged.
