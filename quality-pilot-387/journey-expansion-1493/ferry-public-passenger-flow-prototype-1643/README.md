# Dongjin passenger-flow stage — isolated local candidate

This folder adds two **unregistered physical passenger-flow modules**, not a
completed public walk from the raised Bund or a survey of the new 2026 ferry
pier. The existing mapped berths, ferry-boarding-connection-prototype-1555,
the terminal building proxies, and the vessel geometry remain distinct.

## What the contemporary evidence changes

The Oct 14 2026 Shangguan/Jiefang replacement report, viewable in its
[Phoenix syndication](https://feng.ifeng.com/c/8xEwZeCK6zS), documents the west
pier worksite rather than relying only on historic ferry photos. It shows
parallel long shore-facing structures and their outer transverse steel
connection, white exposed curved overhead truss, blue curved cover, red-brown
picket rails and plank deck, grey lower panels and red waterline. The new
connecting bridge is explicitly captioned. The public-vs-adjacent-cruise lane
assignment and actual post-work geometry cannot be established from this
oblique worksite coverage. The west local module models this observed
arrangement, with arbitrary lane labels and manually authored dimensions.

The [Shanghai Foreign Affairs Office account, Oct 30 2026](https://wsb.sh.gov.cn/ywdt/gzjx/20261030/4474e7f71aea4539b2ad77d866c7bde8.html)
contains an actual Oct 26 street-side Jinling image showing the cream/red
inset TICKETS+ service cabinet, two screens, shallow blue scalloped shade,
adjacent ticket windows, outdoor stainless queue lanes and curved gray
soffit. The new kiosk and queue are independent authored geometry, not
copied artwork, and payment here is simulated only. Government and operator
announcements confirm TICKETS+ service at both terminals from Oct 1.
Dongchang was replaced Nov 12; no current calibrated pier-level footage was
found. East remains an archival 2017/2022 visual archetype: two wide
approaches, central curved waiting shelter and stainless fare-control rails.

The 2017/2018 WQL photos (CC BY-SA 4.0) and 2022 钉钉 station photos (CC BY-SA
4.0), with original verified dimensions/checksums, and source URLs appear
in sources.json. Contemporary news photos were viewed online only, not
downloaded, rehosted, embedded or used as textures. No private panorama
pixels or logos are included. Noto Sans CJK text glyphs use OFL.

## Why it must remain isolated

The closest currently registered east camera is ~891 m from the Dongchang
stop and the current capture inventory contains no east terminal imagery.
The Nov 2026 west survey is the raised promenade only. The previously mapped
provisional west hinge projects onto its black protective railing, not a
surveyed staircase or public ferry entrance. The measured Signal Tower
upper landward stair opening exists, but its lower plaza/street grade and
actual public entrance connection remain unregistered. Upper promenade
access is NOT inferred from a 2D OSM path crossing the rail.

The nearby public/coastal and cruise functions must not be confused. The
historical public ferry plan loop says oneway=yes, but no verified pedestrian
direction or as-built 2026 grade. A 2026 official tourism itinerary confirms
walking from the Bund to Jinling and taking Dongjin, but does not specify
the exact stair or doorway. Keep unregisteredLowerStreet -> localThreshold
disabled until a supported three-dimensional route can be registered.
The best honest interim is an optional separate boarding-stage demo or
clearly labeled transition, not a fictional seamless geographic connection.

## Technical details

- Local X waterward, Y up, Z transverse; X=-1.2 public lower threshold
  candidate, separate exit threshold, X=12 fixed shore hinge, floating
  pontoon shared boat-side gate further out. *No map-space pose has
  been selected.* The previous route's public stop anchors remain unchanged.
- Two rigid, sloping corridor models, exact synthetic hinge/roller Y
  transitions, sloping deck roller slots, shared boat-side gate. West has
  twin distinct walks connected across an open-water void; east has
  broader floating deck. Roofs and structural models are factual visual
  archetypes, not actual 2026 dimensions.
- The model uses provisional 19.3m west/16.7m east bridge spans
  inherited from earlier map footprint proxy, widths authored at 2.3m,
  nominal water Y=-2, deck water offset +0.84m from CP744 boat model.
  Five tide perturbations are synthetic, not a tide forecast, safety
  certification or actual local freeboard.
- Distinct departures and arrivals, optional simulated fare validation,
  arrival-before-departure interlock, no traversal when vessel is sailing.
  Open mesh and separate closed barrier OBJ included.
- 16,726 sampled path checks across both sides and 5 tide configurations;
  minimum modeled center-to-obstacle clearance radius 0.82m against
  0.675m test radius. 33,684 lateral floor/grade samples, exact analytic
  route surface heights (maximum discrepancy <1e-15m, excluding modeled
  sub-centimeter deck ribs). 14,400 logical state combinations passed.
  These are analytic proxy tests, not a full engine collision or as-built
  accessibility certificate.

Run: python build.py, then python state_tests.py.
Produces local OBJ/MTL at nominal and ±1.5m synthetic tide, with separate
closed-state barrier files, report JSON, source metadata, and test outputs.
The generated mixed materials and geometry are deliberately standalone; no
integration or Git commit has been performed here.

## Important post-replacement continuous-walk lead

[City Soundwalks, Shanghai Early Winter Walk & Ferry](https://www.youtube.com/watch?v=r7WdUkuOaAI),
published Dec 2 2026, says filmed Nov 24 2026 at 13:00 (after both pier
replacements). This potentially resolves the missing real approach/boarding
sequence: 20:40 Jinling, 22:35 crossing, 26:51 Dongchang. In ordinary
browser playback, ads cleared but the main video remained black and
buffering at 19:40/20:40 even after selecting 480p and normal seeking.
No video frame, actual new east alignment or walking turn was verified.
No download/extraction/rehost performed; license is unknown so the video is
a viewing-only lead.
