"""Reversible combined physical C-D and curved balcony edge experiment.
Measured source guard/pier shade axes, inferred connecting end segments and
retaining wall. Do not select unless actual independent and translated
views support coherent appearance and all original deck route stays clear."""
import bpy,numpy as np,math,json,runpy,bmesh,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';SCRIPTS=R.parent.parent
def build_edge():
 s=bpy.context.scene
 def call(filename,method):return runpy.run_path(str(SCRIPTS/filename))[method]()
 straight=call('build_signal_cd_measured_guard_2004.py','build')
 right=call('build_signal_mid_right_pier_lamp_2004.py','build')
 report=call('build_signal_mid_balcony_connected_panel_2004.py','build_panel')
 deps=bpy.context.evaluated_depsgraph_get();deck=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=deck.data
 assert not m.has_custom_normals
 uvnames=[x.name for x in m.uv_layers];assert uvnames==['upper metric source UV','Native source tile UV']
 W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());A,B,C=[W(fit[k]['point'])for k in ('leftCurveStart','lowerLeftCurveEnd','lowerRightEnd')]
 a,b=[W(q) for q in json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text())['approxAttachmentPoints']]
 def bounds(o):p=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);return p.min(0),p.max(0)
 cLo,cHi=bounds(bpy.data.objects['1743 C grounded pier']);dLo,dHi=bounds(bpy.data.objects['1743 D grounded pier']);rLo,rHi=bounds(bpy.data.objects['2004 inferred connected right lamp stone plinth diagnostic'])
 D=np.array([dHi[0]-.11,dLo[1]+.09,A[2]],np.float64)
 t0=A-D;t0[2]=0;t0/=np.linalg.norm(t0);t1=C-B;t1[2]=0;t1/=np.linalg.norm(t1);p1=A+t0*.36;p2=B-t1*.36;p1[2]=A[2]-.03;p2[2]=B[2]+.03;TT=np.linspace(0,1,25)
 curve=np.array([(1-t)**3*A+3*(1-t)**2*t*p1+3*(1-t)*t*t*p2+t**3*B for t in TT]);line0=np.linspace(D,A,12)[:-1];line1=np.linspace(B,C,30)[1:];front=np.vstack([line0,curve,line1])
 ob0=json.loads((R/'cd-straight-guard-connected-receiver-private.json').read_text())['components'];ob1=json.loads((R/'mid-balcony-guard-components-private.json').read_text())
 def post(rows,id):
  q=next(x for x in rows if x['root']==id);lo=np.array(q['boundsMin']);hi=np.array(q['boundsMax']);return np.r_[(lo[:2]+hi[:2])*.5,hi[2]-.035]
 oldLeft=post(ob0,3852);oldRight=post(ob1,4680)
 # Short end connectors are modeled between measured fixture footprints and
 # actual adjacent unchanged guard posts, not claimed source measurements.
 cend=np.array([(cLo[0]+cHi[0])*.5,cHi[1]+.015,cHi[2]-.035])
 rend=np.array([rLo[0]-.02,np.clip(C[1],rLo[1]+.12,rHi[1]-.12),rHi[2]-.12])
 # use a monotonic station order for deck edge beyond right pier, even where
 # source curve and modeled return share a nearly equal station.
 if rend[1]>=C[1]-.08:rend[1]=C[1]-.12
 connectors=[]
 def floor(p):
  for shift in (0,-.2,-.4,-.7,-.95,-1.2,-1.5):
   loc=Vector((p[0]+shift,p[1],p[2]+2))
   for _ in range(25):
    ok,l,n,i,o,mat=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
    if not ok:break
    if n.z>.65 and o.name==deck.name:return float(l.z)
    loc=l+Vector((0,0,-.015))
  raise RuntimeError(('No connected deck support',p.tolist()))
 def connector(a,b,name):
  pts=np.linspace(a,b,13);zz=np.array([floor(q) for q in pts]);assert (pts[:,2]-zz).min()>.65
  V=[];F=[];MI=[]
  def tube(Q,r,mi,n):
   Q=np.asarray(Q);st=len(V);tg=np.gradient(Q,axis=0);tg/=np.linalg.norm(tg,axis=1,keepdims=True)
   for p,t in zip(Q,tg):
    x=np.cross(t,[0,0,1] if abs(t[2])<.9 else [1,0,0]);x/=np.linalg.norm(x);y=np.cross(t,x)
    for ph in np.linspace(0,2*np.pi,n,endpoint=False):V.append(tuple(p+r*(math.cos(ph)*x+math.sin(ph)*y)))
   for i in range(len(Q)-1):
    for j in range(n):F.append((st+i*n+j,st+i*n+(j+1)%n,st+(i+1)*n+(j+1)%n,st+(i+1)*n+j));MI.append(mi)
   F.append(tuple(st+j for j in range(n-1,-1,-1)));MI.append(mi);F.append(tuple(st+(len(Q)-1)*n+j for j in range(n)));MI.append(mi)
  tube(pts,.035,0,12)
  for frac in (.18,.31,.44,.57,.70,.83):
   q=pts.copy();q[:,2]=zz+.14+(q[:,2]-zz-.14)*frac;tube(q,.009,1,8)
  for j in (3,8):
   p=pts[j].copy();p[2]=zz[j];tube([p,pts[j+1]],.025,0,8)
  me=bpy.data.meshes.new(name+' mesh');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new(name,me);s.collection.objects.link(o)
  for mat in ['1651 inferred matte iron rail','1651 inferred six cable rails']:me.materials.append(bpy.data.materials[mat])
  me.polygons.foreach_set('material_index',np.array(MI,dtype=np.int32));connectors.append(dict(faces=len(F),groundRays=len(zz),lengthM=float(np.linalg.norm(b-a))))
 connector(oldLeft,cend,'2004 inferred C inlet guard join diagnostic')
 connector(C,rend,'2004 inferred right stone plinth guard join diagnostic')
 # Source line and curve dominate the physical contour. Smooth local
 # transitions around the existing stone footprints preserve their support.
 # Start and end are the actual adjacent old retaining wall knots.
 oldWall=bpy.data.objects['1651 retaining edges and inferred non-notch guard']
 ov=np.asarray([tuple(oldWall.matrix_world@v.co)for v in oldWall.data.vertices])
 knots=[]
 for f in oldWall.data.polygons:
  if 'retaining wall' not in oldWall.data.materials[f.material_index].name:continue
  for x,y,z in ov[list(f.vertices)]:
   if -oldLeft[1]-1< -y < -oldRight[1]+1 and min(oldLeft[0],oldRight[0])-3<x<max(oldLeft[0],oldRight[0])+3:knots.append((-y,x))
 knots=np.array(knots);start=knots[np.argmin(abs(knots[:,0]-(-oldLeft[1]-.23)))];end=knots[np.argmin(abs(knots[:,0]-(-oldRight[1]+.25)))]
 points=[(float(start[0]),float(start[1]))]
 for v in np.vstack([np.linspace(oldLeft,cend,10),np.linspace(a,b,45),front,np.linspace(C,rend,15),[oldRight]]):
  st=-v[1];xx=v[0]+.16
  if st<=points[-1][0]+1e-4 or st>=end[0]-1e-4:continue
  points.append((float(st),float(xx)))
 points.append((float(end[0]),float(end[1])));points=np.array(points);assert np.all(np.diff(points[:,0])>0)
 stations=np.unique(np.r_[points[:,0],np.linspace(points[0,0],points[-1,0],110)])
 edge=np.interp(stations,points[:,0],points[:,1])
 for lo,hi in [(cLo,cHi),(dLo,dHi),(rLo,rHi)]:
  st0=-hi[1];st1=-lo[1];mid=.5*(st0+st1);baseX=hi[0]+.055
  # The pier is a physical stone block. Keep existing deck footprint below
  # it wherever present; small transition taper around source pier.
  w=np.clip(1-np.maximum(np.maximum(st0-stations,stations-st1),0)/.4,0,1)
  edge=np.maximum(edge,edge+(baseX-edge)*w)
 edge[0]=start[1];edge[-1]=end[1]
 path=np.stack([stations,edge],axis=1)
 Z=[]
 for st,x in path:
  p=np.array([x,-st,0.5]);Z.append(floor(p))
 # Freeze actual central walking strip samples before modifying the deck.
 Q=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
 cs=np.array([W(q) for q in Q['C'][49:69]])
 probes=[]
 for a0,b0 in zip(cs[:-1],cs[1:]):
  t=(b0-a0);t[2]=0
  if np.linalg.norm(t)<.05:continue
  t/=np.linalg.norm(t);n=np.array([-t[1],t[0],0.])
  for f in (0.,.5):
   for dx in (-1.0,0.,1.0):
    p=a0+f*(b0-a0)+dx*n
    loc=Vector((p[0],p[1],p[2]+3));z=None
    for _ in range(25):
     ok,l,nn,ii,oo,mm=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
     if not ok:break
     if nn.z>.65 and oo.name==deck.name:z=float(l.z);break
     loc=l+Vector((0,0,-.015))
    if z is not None:probes.append((p,z))
 assert len(probes)>80
 # Candidate visual ground-contact audit for existing anonymous scanned
 # visitors; only ones that relied on removed deck will be hidden in trial.
 people=[]
 for o in s.objects:
  if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('visitor','hsr0','pedestrian')):continue
  lo,hi=bounds(o);xy=(lo[:2]+hi[:2])*.5;station=-xy[1]
  if not path[0,0]<=station<=path[-1,0] or xy[0]<np.interp(station,path[:,0],path[:,1])-.15:continue
  p=np.r_[xy,lo[2]+.35]
  try:z=floor(p)
  except RuntimeError:continue
  if abs(lo[2]-z)<.35:people.append((o,p,z))
 # Private current candidate contour for walking/collision inspection only.
 (R/'mid-balcony-continuous-edge-contour-private.json').write_text(json.dumps({'edge':path.tolist(),'floor':Z}))
 VV=[tuple(v.co)for v in m.vertices];world=np.array([tuple(deck.matrix_world@v.co)for v in m.vertices],np.float64);inv=deck.matrix_world.inverted()
 oldfaces=[];newfaces=[];removed=0;clipped=0;split_count=0;cutArea=0.;uvdata=[np.array([tuple(x.uv)for x in lay.data],np.float64)for lay in m.uv_layers]
 def area(P):
  a=np.asarray([v[0][:2]for v in P]);return abs(float(np.dot(a[:,0],np.roll(a[:,1],-1))-np.dot(a[:,1],np.roll(a[:,0],-1))))*.5
 def clip(poly,fn):
  if not poly:return []
  out=[];a=poly[-1];da=fn(a[0])
  for b in poly:
   db=fn(b[0]);ina=da>=-1.e-8;inb=db>=-1.e-8
   if ina!=inb:
    t=da/(da-db);out.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),None))
   if inb:out.append(b)
   a,da=b,db
  return out
 def append(poly,mat,sm):
  if len(poly)<3 or area(poly)<1e-9:return
  ids=[];uv=[]
  for p,t,ix in poly:
   if ix is None:ix=len(VV);VV.append(tuple(inv@Vector(p)))
   ids.append(ix);uv.append(t)
  newfaces.append((ids,mat,sm,uv))
 for f in m.polygons:
  P=[(world[ix],np.array([uvdata[k][li]for k in range(len(uvnames))]),int(ix))for ix,li in zip(f.vertices,f.loop_indices)]
  xy=np.array([p[0][:2]for p in P]);ss=-xy[:,1];xmin,xmax=xy[:,0].min(),xy[:,0].max();lo,hi=ss.min(),ss.max();a0=area(P)
  if hi<path[0,0] or lo>path[-1,0] or xmax<path[:,1].min()-.01 or a0<1.e-9:
   append(P,f.material_index,f.use_smooth);continue
  # If wholly inside landward side (allow tiny epsilon), preserve original face exactly.
  testx=np.interp(ss,path[:,0],path[:,1]);outside=(ss<path[0,0])|(ss>path[-1,0]);
  if np.all(outside|(xy[:,0]<=testx+1e-7)) and (hi-lo)<.5:
   append(P,f.material_index,f.use_smooth);continue
  pieces=[]
  p=clip(P,lambda x:path[0,0]+x[1]); 
  if len(p)>=3:pieces.append(p)
  for (a,x0),(b,x1) in zip(path[:-1],path[1:]):
   if hi<a or lo>b:continue
   p=clip(P,lambda x:-x[1]-a);p=clip(p,lambda x:b+x[1])
   if len(p)<3:continue
   k=(x1-x0)/(b-a);p=clip(p,lambda x:x0+k*(-x[1]-a)-x[0])
   if len(p)>=3:pieces.append(p)
  p=clip(P,lambda x:-x[1]-path[-1,0])
  if len(p)>=3:pieces.append(p)
  a1=sum(area(p)for p in pieces)
  if a1>a0+.0001:raise RuntimeError(('area increase',f.index,a0,a1))
  diff=max(0.,a0-a1)
  if diff<1e-8:append(P,f.material_index,f.use_smooth);continue
  cutArea+=diff
  if not pieces:removed+=1
  else:
   clipped+=1
   for p in pieces:append(p,f.material_index,f.use_smooth);split_count+=1
 assert 0<cutArea<120,cutArea
 nm=bpy.data.meshes.new('2004 local source-recovered deck edge clipped');nm.from_pydata(VV,[],[a[0]for a in newfaces]);nm.update()
 for mat in m.materials:nm.materials.append(mat)
 for uv in uvnames:nm.uv_layers.new(name=uv)
 for p,(_,mi,sm,uvs) in zip(nm.polygons,newfaces):
  p.material_index=mi;p.use_smooth=sm
  for j,li in enumerate(p.loop_indices):
   for k in range(len(uvnames)):nm.uv_layers[k].data[li].uv=uvs[j][k]
 deck.data=nm
 # Replace local old retaining wall sheets only, preserving other old wall/guard sections.
 old=bpy.data.objects['1651 retaining edges and inferred non-notch guard']
 # After earlier guard cleanup polygon indices have shifted; find wall polygons by exact
 # material and bounds within observed cut span, not stale face indices.
 ov=np.asarray([tuple(old.matrix_world@v.co)for v in old.data.vertices]);fids=[]
 for f in old.data.polygons:
  if 'retaining wall'in old.data.materials[f.material_index].name:
   a=ov[list(f.vertices)];ss=-a[:,1]
   if ss.min()>=path[0,0]-1.e-5 and ss.max()<=path[-1,0]+1.e-5 and a[:,0].min()>path[:,1].min()-1.0:fids.append(f.index)
 bm=bmesh.new();bm.from_mesh(old.data);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in fids],context='FACES');bm.to_mesh(old.data);bm.free();old.data.update()
 # Inferred vertical edge, same prior granite material, connected to existing
 # lower base at old modeled retaining height. No new walking floor/route.
 V=[];F=[]
 for (station,x),z in zip(path,Z):V.extend([(x,-station,z-.004),(x,-station,-5.56)])
 for i in range(len(path)-1):F.append((2*i,2*i+1,2*i+3,2*i+2))
 wm=bpy.data.meshes.new('2004 new local retaining edge mesh');wm.from_pydata(V,[],F);wm.update();wo=bpy.data.objects.new('2004 inferred local curved retaining edge diagnostic',wm);s.collection.objects.link(wo);wm.materials.append(bpy.data.materials['1651 inferred retaining wall pale granite'])
 bpy.context.view_layer.update()
 deps=bpy.context.evaluated_depsgraph_get()
 def exact_deck(p):
  loc=Vector((p[0],p[1],p[2]+3))
  for _ in range(25):
   ok,l,n,i,o,mat=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
   if not ok:break
   if n.z>.65 and o.name==deck.name:return float(l.z)
   loc=l+Vector((0,0,-.015))
  return None
 checks=[exact_deck(p) for p,z in probes];assert all(k is not None and abs(k-z)<.03 for k,(_,z) in zip(checks,probes)), 'Central supported strip changed'
 removedPeople=[]
 for obj,p,z in people:
  k=exact_deck(p)
  if k is None or abs(k-z)>.25:obj.hide_render=True;removedPeople.append(obj.name)
 ring=call('build_signal_cd_lifebuoy_2004.py','build')
 bpy.context.view_layer.update()
 return {**report,'centralRouteSupportRays':len(probes),'unsupportedPriorStaticVisitorsHidden':len(removedPeople),'scenicLifebuoy':ring,'straightGuard':straight,'rightLamp':right,'inferredJoins':connectors,'localDeckAreaRemovedM2':float(cutArea),'fullyRemovedDeckFaces':removed,'clippedDeckFaces':clipped,'replacementDeckPieces':split_count,'deckUvLayersPreserved':uvnames,'localOldRetainingFacesRemoved':len(fids),'newRetainingFaces':len(F),'contourDeckSupportRays':len(Z),'limits':'Combined diagnostic coherent source-shaped clipping; straight and curved guard source constrained, rear sign observed, source right lamp on inferred stone footing; end joins and retaining depth modeled. No navigation change. Independent actual walking validation required before selection.'}

if __name__=='__main__':
 report=build_edge();print(json.dumps(report),flush=True);(R/'mid-balcony-continuous-edge-trial-public.json').write_text(json.dumps(report,indent=2))
