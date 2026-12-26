"""Read-only mesh/subset export for actual tower seam diagnostics; no scene edits."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/journey-expansion-1493/shanghai-118f-single-skin-candidate';O=p/'host-context-1612';O.mkdir(exist_ok=True)
C=[1440.6817349069486,461.4545047418858]
out={};names=('measured upperLandmarks','Shanghai Tower physical lower shell','SWFC physical','Jin Mao physical')
for ob in bpy.data.objects:
 if ob.type!='MESH' or not any(ob.name.startswith(n) for n in names):continue
 m=ob.data;m.calc_loop_triangles()
 V=np.asarray([tuple(ob.matrix_world@v.co) for v in m.vertices],dtype='f4')[:,[0,2,1]];V[:,2]*=-1
 F=np.asarray([list(f.vertices) for f in m.loop_triangles],'i4')
 M=np.asarray([f.material_index for f in m.loop_triangles],'i4')
 safe=''.join(c if c.isalnum() else '-' for c in ob.name)
 np.savez_compressed(O/(safe+'.npz'),V=V,F=F,M=M)
 out[ob.name]={'triangles':len(F),'vertices':len(V),'boundsWorld':[V.min(0).tolist(),V.max(0).tolist()],'materialNames':[m.name if m else None for m in m.materials],'mesh':safe+'.npz'}
 if ob.name=='measured upperLandmarks':
  r=np.linalg.norm(V[:,[0,2]]-C,axis=1);ok=r<80;rr=[]
  for y in range(450,626,5):
   ix=ok&(V[:,1]>=y)&(V[:,1]<y+5)
   if ix.any():rr.append({'lowerY':y,'vertices':int(ix.sum()),'radiusPercentile':np.percentile(r[ix],[0,10,50,90,100]).tolist()})
  out[ob.name]['shanghaiLocalRadialProfile']=rr
(O/'host-context-summary-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
