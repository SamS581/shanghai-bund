"""Estimate a conservative upper bound on the over-high mapped west
building 1196704494 from independently registered training sky rays.
Keep full footprint; reject inferred height if fresh heldout render worsens.
"""
import bpy,json,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'west-context-806'
M={int(q['key'][5:]):q for q in json.load(open(p/'white-facade-front-707/manifest.json'))['sources']}
a=json.load(open(d/'audit-807-private.json'));q=next(x for x in a['repeat'] if x['name']=='solid building 1196704494');ob=bpy.data.objects[q['name']]
verts=[ob.matrix_world@v.co for v in ob.data.vertices];faces=[tuple(f.vertices) for f in ob.data.polygons];tree=BVHTree.FromPolygons(verts,faces,all_triangles=False)
def B(P):return Vector((float(P[0]),float(-P[2]),float(P[1])))
rows=[];vals=[]
for r in q['views']:
 k=int(r['station']);m=M[k];C=B(m['cameraWorldM']);R=np.array(m['rotationWorldToCamera']);K=np.array(m['intrinsicsNormalized']);I=np.load(d/f'{k}-model-ids-private.npy');sky=np.load(d/f'{k}-sky807-private.npy');hit=(I==r['id'])&sky;heights=[]
 for y,x in np.argwhere(hit):
  su=(x*2+1)*1440/840;sv=(y*2+1)*1440/840;ray=B(np.array([(su/1440-K[2])/K[0],(sv/1440-K[3])/K[1],1.])@R).normalized()
  co,no,j,dis=tree.ray_cast(C,ray,3000.)
  if j is not None:heights.append(co.z)
 vals+=heights
 rows.append({'station':k,'confirmedSkyRays':len(heights),'hitHeightQuantilesM':np.percentile(heights,[0,2,5,10,25,50,75,100]).tolist()})
# 5th percentile per view is a robust upper bound, and the smallest is
# conservative across views. Calibrate only with training images.
cap=min(r['hitHeightQuantilesM'][2] for r in rows)-.75
report={'object':q['name'],'previousRoofWorldM':max(v.z for v in verts),'previousBaseWorldM':min(v.z for v in verts),'candidateRoofWorldM':float(cap),'views':rows,'limits':'Recorded empty sky supplies an approximate upper-bound on height given a fixed mapped footprint. No claim of exact roof height; 5th percentile cap is robust heuristic. Test actual independent holdout images before selecting.'}
(d/'height-808-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
