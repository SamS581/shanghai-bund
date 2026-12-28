"""Read-only existing C fixture and source-reassociated target receiver.
Check material-defined shade axis, pier bounds, actual deck supports and local
clearance before moving any group; preserve all source-private coordinates."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';fit=json.loads((R/'old-c-lamp-native-fit-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);targetTop=W(fit['points']['top']);targetBottom=W(fit['points']['bottom'])
s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();pole=bpy.data.objects['1743 C grounded pole-shade'];pier=bpy.data.objects['1743 C grounded pier']
def world(obj):return np.array([tuple(obj.matrix_world@v.co)for v in obj.data.vertices],np.float64)
P=world(pole);G=world(pier)
shadeMat=next(j for j,m in enumerate(pole.data.materials)if m and 'opal tapered shade' in m.name)
v=set(k for f in pole.data.polygons if f.material_index==shadeMat for k in f.vertices);S=P[list(v)];slo,shi=S.min(0),S.max(0);axis=(slo+shi)/2
delta=targetTop[:2]-axis[:2];glo,ghi=G.min(0),G.max(0);gc=(glo+ghi)/2
# Receiver checks at translated pier corners and center, excluding the existing
# C fixture itself when ray hits where old location overlaps new.
rxy=np.array([gc[:2]+delta,glo[:2]+delta,ghi[:2]+delta,[glo[0]+delta[0],ghi[1]+delta[1]],[ghi[0]+delta[0],glo[1]+delta[1]]]);rayRows=[]
for pt in rxy:
 u=Vector((pt[0],pt[1],ghi[2]+2));hits=[];deck=None
 for _ in range(35):
  hit,l,n,ix,o,ma=s.ray_cast(deps,u,Vector((0,0,-1)),distance=15)
  if not hit:break
  hits.append({'object':o.name,'z':float(l.z),'normalZ':float(n.z)})
  if n.z>.65 and ('upper path'in o.name.lower() or 'upper deck'in o.name.lower() or 'promenade'in o.name.lower()):
   deck=float(l.z);break
  u=l+Vector((0,0,-.015))
 rayRows.append({'point':pt.tolist(),'deckZ':deck,'hits':hits[:8]})
 lights=[{'name':o.name,'position':list(o.matrix_world.translation),'energy':float(o.data.energy),'type':o.data.type}for o in s.objects if o.type=='LIGHT' and ('1743' in o.name or '1743' in o.data.name)]
 # Actual route clearance using nearby calibrated path segments.
 Q=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=np.array([W(p)for p in Q['C'][48:64]])[:,:2]
 def sd(p,a,b):
  v=b-a;return np.linalg.norm(p-(a+np.clip(np.dot(p-a,v)/max(np.dot(v,v),1.e-10),0,1)*v))
 clearance=min(sd(pt,a,b)for pt in rxy for a,b in zip(cam[:-1],cam[1:]))
 old={'axis':axis.tolist(),'shadeZ':[float(slo[2]),float(shi[2])],'poleBounds':[P.min(0).tolist(),P.max(0).tolist()],'pierBounds':[glo.tolist(),ghi.tolist()],'poleObject':pole.name,'pierObject':pier.name,'lights':lights}
 d={'old':old,'targetTop':targetTop.tolist(),'targetBottom':targetBottom.tolist(),'horizontalDelta':delta.tolist(),'receiverRays':rayRows,'sourceRouteClearanceM':float(clearance)}
 (R/'old-c-lamp-receiver-audit-private.json').write_text(json.dumps(d,indent=2))
 print('target delta',delta,'old shade',slo[2],shi[2],'target',targetBottom[2],targetTop[2],'deck supports',[x['deckZ']for x in rayRows],'route clearance',clearance,'lights',lights,flush=True)

# Actual deck mesh topology and layers for localized source-edge clipping.
deck=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=deck.data;vv=np.array([tuple(deck.matrix_world@v.co)for v in m.vertices]);lo=np.array([205.,-525.,-4.]);hi=np.array([215.,-513.,0.]);near=[]
for poly in m.polygons:
 P=vv[list(poly.vertices)]
 if np.all(P.max(0)>=lo)and np.all(P.min(0)<=hi):
  near.append({'face':poly.index,'vertices':list(poly.vertices),'worldBounds':[P.min(0).tolist(),P.max(0).tolist()],'material':poly.material_index})
D={'object':deck.name,'verts':len(m.vertices),'faces':len(m.polygons),'uvLayers':[x.name for x in m.uv_layers],'attributes':[(x.name,x.domain,x.data_type)for x in m.attributes],'materials':[x.name if x else None for x in m.materials],'localFaces':near}
(R/'mid-balcony-deck-clipping-audit-private.json').write_text(json.dumps(D,indent=2));print('deck',D['verts'],D['faces'],'UVs',D['uvLayers'],'attrs',D['attributes'],'localFaces',len(near),flush=True)
