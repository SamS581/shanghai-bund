"""Actual photographed light positions from three highly supported
stationary bright points; visual confirmations in training crops.
Physical lamp poles/curved arms are analogues, watts inferred not measured.
Reject unconfirmed/occluded grid points."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'street-lights-755';A=json.load(open(d/'anchors-private.json'))['rows'];R=np.array(json.load(open(p/'central-road-728/mapped-cross-sections-728-private.json')))
metal=bpy.data.materials.new('761 painted street lamp metal');metal.use_nodes=True;b=metal.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.035,.04,.038,1);b.inputs['Metallic'].default_value=.62;b.inputs['Roughness'].default_value=.52
lens=bpy.data.materials.new('761 warm street lamp glass');lens.use_nodes=True;b=lens.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.68,.45,.17,1);b.inputs['Roughness'].default_value=.18;b.inputs['Emission Color'].default_value=(1.,.60,.20,1);b.inputs['Emission Strength'].default_value=0.
# Batched mesh construction avoids repeated scene-wide dependency graph
# refresh caused by mesh operators in the million-face physical scene.
V=[];F=[];I=[]
def tube(name,a,b,r0,r1,mat):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);n=b-a;ll=np.linalg.norm(n)
 if ll<.001:return
 n/=ll;u=np.cross(n,[0,0,1] if abs(n[2])<.9 else [1,0,0]);u/=np.linalg.norm(u);v=np.cross(n,u);k=len(V);segments=12
 for P,r in [(a,r0),(b,r1)]:
  for i in range(segments):
   t=i*2*np.pi/segments;V.append(P+r*(u*np.cos(t)+v*np.sin(t)))
 for i in range(segments):F.append((k+i,k+(i+1)%segments,k+segments+(i+1)%segments,k+segments+i));I.append(0 if mat==metal else 1)
def ellipsoid(name,loc,scale,mat):
 loc=np.asarray(loc);scale=np.asarray(scale);k=len(V);nlon=16;nlat=8
 for a in np.linspace(-np.pi/2,np.pi/2,nlat+1):
  for th in np.linspace(0,2*np.pi,nlon,endpoint=False):
   V.append(loc+scale*np.array([np.cos(a)*np.cos(th),np.cos(a)*np.sin(th),np.sin(a)]))
 for j in range(nlat):
  for i in range(nlon):F.append((k+j*nlon+i,k+j*nlon+(i+1)%nlon,k+(j+1)*nlon+(i+1)%nlon,k+(j+1)*nlon+i));I.append(0 if mat==metal else 1)
rows=[]
for i in [0,1,2]:
 q=A[i];x,y,z=q['centerXYZ'];g=float(np.interp(z,R[:,0],R[:,3]));base=x-1.65 if i else -27.44;P=np.array([base,-z,g]);Q=np.array([x,-z,y]);top=P.copy();top[2]=y-.65
 tube('761 photographed lamp approximate pole',P,top,.085,.055,metal)
 # Smooth bent arm, using actual emitter anchor and estimated pole foot.
 B=np.array([top,top+[0,0,.50],Q+[-.45,0,.22],Q]);pts=[]
 for t in np.linspace(0,1,12):pts.append((1-t)**3*B[0]+3*t*(1-t)**2*B[1]+3*t*t*(1-t)*B[2]+t**3*B[3])
 for a,b in zip(pts,pts[1:]):tube('761 curved arm analogue',a,b,.047,.039,metal)
 ellipsoid('761 emitted lens actual center',Q,(.24,.12,.055),lens);ellipsoid('761 shade physical analogue',Q+[0,0,.13],(.29,.14,.10),metal)
 # Real mounted positional source; estimated illumination distribution.
 light=bpy.data.lights.new('761 calibrated position warm street source','POINT');light.color=(1.,.57,.22);light.energy=0.;light.shadow_soft_size=.27;ob=bpy.data.objects.new('761 actual-position street lamp light',light);bpy.context.collection.objects.link(ob);ob.location=Q+[0,0,-.03]
 rows.append({'gridAnchor':i,'brightTrainingViews':q['independentBrightViews'],'sourceCameraSpanM':q['cameraSpanM'],'fixtureHeightM':float(y-g)})
me=bpy.data.meshes.new('761 batched source-position fixtures');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('761 complete source-position street fixtures',me);bpy.context.collection.objects.link(o);me.materials.append(metal);me.materials.append(lens)
for f,i in zip(me.polygons,I):f.material_index=i;f.use_smooth=True
rep={'verifiedCandidateFixtures':len(rows),'fixtures':rows,'limits':'Actual bright point aligns across visually inspected training crops; poles and shade approximated; no measured radiant power or precise streetlight hardware. Other grid points rejected or occluded.'};(d/'verified-761-public.json').write_text(json.dumps(rep,indent=2));print('761',rep,flush=True)
