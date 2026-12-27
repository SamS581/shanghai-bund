"""Actual east-facing local source45 ray hits and source silhouette mismatch audit.
Read-only current scene. Identify which physical/photographic scene layers create
skyline distortion rather than guessing from names. No reconstruction/fitting here."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
from PIL import Image
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-skyline-audit-1957';O.mkdir(exist_ok=True);W=J/'signal-north-water-1951';Q=next(q for q in json.load(open(W/'water-extra-cameras-public.json'))if q['row']==45);src=np.asarray(Image.open(W/'water-reserve-45-private.png').convert('RGB'),float)/255;s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
C=np.array(Q['C']);f=np.array(Q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);W0,H0,F=Q['W'],Q['H'],Q['F']
def w(p):return Vector((p[0],-p[2],p[1]))
# Source-only sky mask: estimate smooth sky color at each y from uncontaminated
# sky columns where possible; this is a visual heuristic, not semantic segmentation.
skycol=[]
for y in range(H0):
 left=src[y,0:40];right=src[y,800:840];z=np.concatenate([left,right]);skycol.append(np.percentile(z,70,axis=0))
skycol=np.asarray(skycol)
hits=[];groups=collections.Counter();skyFalse=collections.Counter();builtMiss=0
for y in range(62,315,4):
 for x in range(120,840,4):
  ray=f+(x-(W0-1)/2)*r/F-(y-(H0-1)/2)*u/F;ray/=np.linalg.norm(ray)
  # Closest actual rendered object visible in this geometric ray. Alpha-masked overlays
  # may be visually transparent; report that limitation rather than assume.
  hit,P,normal,ix,ob,_=s.ray_cast(deps,w(C),w(ray),distance=16000.)
  rgb=src[y,x];isSky=bool(np.linalg.norm(rgb-skycol[y])<.085 and rgb.mean()>.5)
  if not hit:
   builtMiss+=int(not isSky)
   hits.append([x,y,'sky','',None,isSky]);continue
  name=ob.original.name;material=None
  try:
   matindex=ob.data.polygons[ix].material_index;material=ob.material_slots[matindex].material
  except (IndexError,AttributeError):pass
  m=material.name if material else ''
  dist=float((P-w(C)).length);groups[(name,m)]+=1
  if isSky:skyFalse[(name,m)]+=1
  hits.append([x,y,name,m,dist,isSky])
out={'limits':'Actual calibrated source45 geometric raycast into current selected scene. Alpha textures may be transparent to render; source sky heuristic imperfect, use ablation and visual test before editing. Does not classify identity or assign geometry by itself.','sampleCount':len(hits),'noHitNonSkyHeuristic':builtMiss,'topHits':[{'object':k[0],'material':k[1],'samples':v}for k,v in groups.most_common(70)],'sourceSkyAgainstSolid':[{'object':k[0],'material':k[1],'samples':v}for k,v in skyFalse.most_common(50)]}
# Full local debug rays private; sanitized counts in public report.
(O/'east-skyline-source45-hits-private.json').write_text(json.dumps(hits));(O/'east-skyline-layer-audit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['topHits'][:14],indent=2))
