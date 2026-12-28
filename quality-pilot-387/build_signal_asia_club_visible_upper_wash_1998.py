"""Source-inspired upper facade accents aimed at actual visible physical
stone surfaces. The earlier mid-height narrow trial did not materially
reach the visible wall. Fixture mount/output are inferred render values."""
from pathlib import Path
import bpy,numpy as np,json,math,collections
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
P=np.array([x['xyz']for x in json.loads((R/'asia-club-wash-visible-surface-private.json').read_text())]);walls=json.loads((R/'asia-club-wall-planes-private.json').read_text());G=collections.defaultdict(list)
for x in walls:
 if x['visibleFacing']>=.55:G[x['material']].append(x)
groups=[]
for mat,f in G.items():
 V=np.concatenate([x['verticesXYZ']for x in f]);n=np.array(f[0]['outwardToCamera']);n/=np.linalg.norm(n);t=np.cross([0.,0.,1.],n);t/=np.linalg.norm(t);groups.append((V,n,t))
# Select visible facade samples in each known wall plane vicinity, distributed
# along the wall and actual exposed height. No reference image pixels enter
# this geometry-based aim selection.
planes=np.array([np.abs((P-V.mean(0))@n)for V,n,t in groups]);assign=np.argmin(planes,axis=0);report=[]
for j,(V,n,t) in enumerate(groups):
 p=P[(assign==j)&(planes[j]<3.0)]
 if not len(p):continue
 bottom=V[:,2].min();top=V[:,2].max();along=p@t;span=np.ptp(along);cuts=np.linspace(along.min()-.01,along.max()+.01,max(3,round(span/4.0)+1))
 for k,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
  seg=p[(along>=lo)&(along<hi)]
  if len(seg)<4:continue
  # Actual visible wall upper quartile and median bands.
  for level,q in [('upper',.73),('mid',.40)]:
   h0=np.quantile(seg[:,2],q);c=np.median(seg,axis=0);target=seg[np.argmin(np.linalg.norm(seg-np.array([c[0],c[1],h0]),axis=1))];target=Vector(target-n*.09)
   cand=[]
   for offset in [.8,1.4,2.0,3.,4.]:
    for below in [4.,6.,8.,10.,12.]:
     loc=target+Vector(n*offset)+Vector((0,0,-below));mount=loc.z
     if mount<bottom+.9 or mount>top-1:continue
     direction=target-loc;dist=direction.length;hit,l,nn,ix,o,ma=s.ray_cast(deps,loc,direction.normalized(),distance=dist+.6)
     if not hit or not o.name.startswith('1651 Asia and Club licensed reference geometry')or (l-loc).length<.76*dist or abs(l.z-target.z)>2.0:continue
     score=abs(offset-1.5)*.3+abs(below-8)*.08+abs(l.z-target.z)*.4;cand.append((score,loc.copy(),direction.copy(),dist))
   if not cand:continue
   _,loc,direction,dist=min(cand,key=lambda v:v[0]);name=f'1998 visible stone warm {j}-{k}-{level}';d=bpy.data.lights.new(name,'SPOT')
   # Native warm-white approximation, not electrical power or exact CCT
   # calibration. Published 2700K family used as appearance constraint.
   d.energy=3200. if level=='upper'else 1900.
   d.color=(1.0,.53,.21);d.spot_size=math.radians(23 if level=='upper'else 17);d.spot_blend=.64;d.shadow_soft_size=.13
   ob=bpy.data.objects.new(name,d);s.collection.objects.link(ob);ob.location=loc;ob.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();report.append({'wall':j,'band':level,'beamDegrees':math.degrees(d.spot_size),'renderEnergyWInferred':float(d.energy),'aimDistanceM':dist})
assert len(report)>=3,len(report)
(R/'asia-club-visible-upper-wash-public.json').write_text(json.dumps({'limits':'Approximate warm-white native spots aimed only at actual visible modeled surfaces; fixture mounting and render power inferred, not onsite survey. Existing scene, sky/exposure and other lights unchanged.','lights':report,'targetVisibleSamples':len(P),'sourceReferences':['https://www.fmsp.com/projects/shanghai-bund/','https://www.signify.com/global/our-company/news/press-releases/2019/20190321-signify-illuminates-shanghai-bund-with-tunable-white-led-to-show-historic-buildings-in-the-best-light']},indent=2));print('upper visible surface lights',len(report),flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-night-asia-club-visible-upper-wash-1998-trial.blend'))
