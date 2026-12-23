"""Summarize measured image-center coverage, not reconstructed surface coverage."""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument("catalog",type=Path);p.add_argument("report",type=Path);p.add_argument("figure",type=Path);a=p.parse_args()
rows=json.loads(a.catalog.read_text())
def xz(r):
    lon,lat=(r.get("computed_geometry") or r["geometry"])["coordinates"]
    return [(lon-121.48613)*111195*math.cos(math.radians(31.2397)),(31.2397-lat)*111195]
rows.sort(key=lambda r:r["captured_at"]); groups=defaultdict(list)
for r in rows:groups[r["sequence"]].append(r)
zs=np.array([xz(r)[1] for r in rows]);inside=np.array([(z>=-200 and z<=290) for z in zs])
target=np.linspace(-200,290,491); nearest=np.min(np.abs(zs[:,None]-target[None,:]),axis=0)
pts=np.array([xz(r) for r in rows]);dist=np.linalg.norm(np.diff(pts,axis=0),axis=1)
maprows=np.array(json.loads(Path("data/promenade-osm.json").read_text())["rows"],float)
summary={"source":"Mapillary public image API: eight November 20, 2026 sequences; images CC BY-SA 4.0; provider-derived mesh licensing assessed separately.","imageCount":len(rows),"widthHeight":[7680,3840],"targetZ":[-200,290],"imagesWithinTargetLongitudinalExtent":int(inside.sum()),"bufferedAcquisitionCount":int(((zs>=-240)&(zs<=330)).sum()),"nearestLongitudinalCameraM":{"median":float(np.median(nearest)),"max":float(nearest.max())},"sequencePathLengthM":float(sum(np.linalg.norm(np.diff(np.array([xz(r) for r in rr]),axis=0),axis=1).sum() for rr in groups.values())),"maxAdjacentCameraGapM":float(dist.max()),"sequences":[]}
for k,rr in groups.items():
    xy=np.array([xz(r) for r in rr]);summary["sequences"].append({"sequenceId":k,"count":len(rr),"startImage":rr[0]["id"],"endImage":rr[-1]["id"],"zRange":[float(xy[:,1].min()),float(xy[:,1].max())],"capturedAtStart":rr[0]["captured_at"],"pathLengthM":float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())})
summary["images"]=[{"id":str(r["id"]),"sequence":r["sequence"],"capturedAt":r["captured_at"],"computedLngLat":(r.get("computed_geometry") or r["geometry"])["coordinates"],"xzM":xz(r),"dimensions":[r["width"],r["height"]]} for r in rows]
a.report.write_text(json.dumps(summary,indent=2)+"\n")
fig,ax=plt.subplots(figsize=(8.5,11),facecolor="#f7f9fc");ax.set_facecolor("#f7f9fc")
ax.fill_betweenx(maprows[:,0],maprows[:,3],maprows[:,4],color="#b6cfb8",alpha=.7,label="Mapped walkable strip (OSM)")
ax.axhspan(-200,290,color="#3b82f6",alpha=.08,label="490 m target interval")
for i,(k,rr) in enumerate(groups.items()):
    xy=np.array([xz(r) for r in rr]);ax.plot(xy[:,0],xy[:,1],".-",lw=1.3,ms=4,label=f"{i+1}: {len(rr)} panoramas")
ax.axhline(-200,color="#1f5ea8",ls="--",lw=1);ax.axhline(290,color="#1f5ea8",ls="--",lw=1)
ax.set_ylim(460,-500);ax.set_xlim(-50,150);ax.set_aspect("auto");ax.set_xlabel("East of project origin (m)");ax.set_ylabel("South of project origin (m)");ax.grid(alpha=.15)
fig.suptitle("Continuous November 2026 360° capture",fontsize=18,fontweight="bold",y=.97);ax.set_title(f"{len(rows)} original 7680 × 3840 frames • {inside.sum()} in target latitude band\nMaximum longitudinal gap to a camera: {nearest.max():.1f} m",fontsize=11)
ax.legend(loc="upper right",fontsize=8,framealpha=.9)
fig.text(.08,.035,"Camera positions: Mapillary API (computed coordinates); walkway: OpenStreetMap contributors.\nCamera-center coverage is not proof of complete surface visibility or surveyed accuracy.",fontsize=8,color="#40536b")
fig.subplots_adjust(bottom=.11,top=.89);fig.savefig(a.figure,dpi=160,bbox_inches="tight");print(json.dumps({k:v for k,v in summary.items() if k not in ("images","sequences")},indent=2))
