"""Candidate-only upper-host shape transition for 118F translated look.
The prior host proxy intrudes beyond the estimated single-skin edge.
Constrain only local Shanghai Tower vertices below deck, taper to the
retained shell below the last 40m. This is continuity repair, not survey."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_shanghai_single_skin_1609.py').read_text()
head=src.split('keys=sys.argv')[0].replace("O=D/'actual-1609'","O=D/'actual-1613'")
exec(compile(head,'single_skin_1609','exec'))
# Reproduce estimated existing 144-bay perimeter, independently from the
# floor geometry's opaque faces. Angular interpolation of polygon-ray
# intersections gives exact radius at any vertex direction.
old=np.load(J/'shanghai-118f-interior-prototype/shanghai-118f-mesh.npz');g=old['vertices'][np.unique(old['triangles'][old['material_ids']==4])]
Q=np.unique(g[g[:,1]<543][:,[0,2]],axis=0).astype(float);C0=Q.mean(0);Q=Q[np.argsort(np.arctan2(Q[:,1]-C0[1],Q[:,0]-C0[0]))];L=np.linalg.norm(np.roll(Q,-1,axis=0)-Q,axis=1);S=np.r_[0,np.cumsum(L)];P=np.stack([np.interp(np.arange(144)*S[-1]/144,S,np.r_[Q[:,k],Q[0,k]]) for k in range(2)],axis=1)
# all old faces above floor-.25 were removed by 1609. Adapt isolated
# local tower geometry in remaining old shape, not surrounding towers.
ob=bpy.data.objects.get('measured upperLandmarks');V=np.array([tuple(ob.matrix_world@v.co)for v in ob.data.vertices]);W=np.stack([V[:,0],V[:,2],-V[:,1]],1);xz=W[:,[0,2]];d=xz-C0;r=np.linalg.norm(d,axis=1);sel=(r>1)&(r<80)&(W[:,1]>=floor-40)&(W[:,1]<=floor-.10)
ii=np.flatnonzero(sel)
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
a=P-C0;e=np.roll(P,-1,axis=0)-P
caps=[]
for j in ii:
 ray=d[j]/r[j];den=cross(np.broadcast_to(ray,e.shape),e);ok=np.abs(den)>1e-12;rr=np.full(len(e),np.inf);s0=np.full(len(e),np.inf);rr[ok]=cross(a,e)[ok]/den[ok];s0[ok]=cross(a,np.broadcast_to(ray,a.shape))[ok]/den[ok];hit=rr[(rr>0)&(s0>=-1e-8)&(s0<=1+1e-8)]
 caps.append(float(hit.min()) if len(hit) else float(r[j]))
depth=floor-W[ii,1];caps=np.array(caps)+.14*depth-.08
# full near-deck constraint, transitioning smoothly lower down; no
# outward bulging where existing profile is already narrower.
t=np.clip((40-depth)/28,0,1);blend=t*t*(3-2*t);target=np.minimum(r[ii],caps);newr=r[ii]+blend*(target-r[ii]);xy=C0+d[ii]*(newr/r[ii])[:,None];inv=ob.matrix_world.inverted()
changed=0
for j,newxz,rad in zip(ii,xy,newr):
 if abs(rad-r[j])<1e-5:continue
 ob.data.vertices[int(j)].co=inv@Vector((newxz[0],-newxz[1],W[j,1]));changed+=1
ob.data.update();bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Follow through candidate local clear glass, not just first-hit results.
def ray(camera,x,y):
 fw=np.array(camera['forwardWorld']);fw/=np.linalg.norm(fw);rot=world(fw).to_track_quat('-Z','Y');h=math.tan(math.radians(camera['horizontalFovDeg'])/2)
 direction=rot@Vector((x*h,y*h*s.render.resolution_y/s.render.resolution_x,-1));direction.normalize();r0=world(camera['cameraWorldM']);origin=r0.copy();hits=[]
 for i in range(10):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,origin,direction,distance=20000)
  if not hit:break
  mid=obj.data.polygons[idx].material_index if obj.type=='MESH' and idx<len(obj.data.polygons) and idx>=0 else None;xx=[float(pt.x),float(pt.z),float(-pt.y)];hits.append({'name':obj.name,'materialId':mid,'worldM':xx,'distanceM':float((pt-r0).length)})
  if obj.name=='1609 actual 118F single-skin candidate' and mid==4:origin=pt+direction*.002
  elif obj.name=='1609 transparent rendered north signage':origin=pt+direction*.002
  else:break
 return hits
records={}
for key in ['north-near','northwest-wide','east-near','south-near','1555-exact-location']:
 c=q['cameras'][key];rows0=[]
 for x in [-.62,-.3,0.,.3,.62]:
  for y in [-.75,-.5,-.25,0,.25,.5,.75]:
   hits=ray(c,x,y);rows0.append({'x':x,'y':y,'hits':hits})
 records[key]=rows0
summary={}
for k,arr in records.items():
 n=[a for a in arr if any(h['name']=='1609 actual 118F single-skin candidate' and h['materialId']==4 for h in a['hits'])]
 v=[a for a in n if a['hits'][-1]['name']=='measured upperLandmarks'];local=[a for a in v if np.linalg.norm(np.array(a['hits'][-1]['worldM'])[[0,2]]-C0)<80]
 summary[k]={'rays':len(arr),'glassRays':len(n),'allLegacyUpperHits':len(v),'localHostUpperHits':len(local),'localDistanceRange':[min(a['hits'][-1]['distanceM']for a in local),max(a['hits'][-1]['distanceM']for a in local)]if local else []}
rep={'verticesInScope':len(ii),'verticesChanged':changed,'largestShiftM':float(np.max(r[ii]-newr)),'transitionDepthM':40,'nearDeckCapRateMPerM':.14,'glazingPerimeterM':float(L.sum()),'postGlassAudit':summary,'limits':'Candidate local host boundary shaped to prior estimated perimeter, not measured Shanghai Tower geometry. Only old shell below deck within 80 m changed; unrelated landmarks retained. No certified as-built or outside view claim.'}
(O/'candidate-taper-1613-summary-public.json').write_text(json.dumps(rep,indent=2));(O/'candidate-taper-1613-rays-public.json').write_text(json.dumps(records,indent=2));print(rep,flush=True)
# Neutral day and moderate physical atmospheric distance attenuation:
# optional, but compare pure geometry first under previous lighting.
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['north-near'];s.cycles.samples=16;s.cycles.use_denoising=False;rows=[]
for key in keys:
 ca=q['cameras'][key];C1=np.array(ca['cameraWorldM']);fw=np.array(ca['forwardWorld']);cam=s.camera;cam.location=world(C1);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36/(2*math.tan(math.radians(ca['horizontalFovDeg'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':C1.tolist(),'actualRender':True,'seconds':time.time()-t0});(O/'render-1613-public.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
