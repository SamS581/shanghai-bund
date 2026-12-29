"""Reversible source-region tree replacement candidate. Actual training
depth clusters locate smaller street foliage just behind hedge. Old source
canopy assets only hidden where actual west reserve ray audit found visually
mismatched tall crowns; original base scenes are preserved."""
import bpy,numpy as np,json,runpy,re
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
M=runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material'];tubes=M['tubes']
def build():
 Q=json.load(open(R/'original-corridor-tree-clusters-private.json'));H=json.load(open(R/'original-corridor-hedge-fit-private.json'));front=np.array(H['front']);ss=np.array(H['stations']);u=np.c_[np.array(H['outwardLand']),np.zeros(len(front))]
 audit=json.load(open(R/'original-corridor-west-object-audit-private.json'));groups=set()
 for q in audit:
  name=q['object'];m=re.match(r'(2004 source canopy dense verge foliage \d+) (?:branch|leaf|trunk)',name)
  if m:groups.add(m.group(1))
 # Additional actual source-supported facade visibility rays identify the
 # same over-tall generic foliage family in this local view. Require
 # multiple actual intersections, not a blanket vegetation removal.
 vfile=R/'original-corridor-west-facade-visibility-private.json'
 if vfile.exists():
  vis=json.load(open(vfile));counts={}
  for v in vis.values():
   for name,count in v['otherHits'].items():
    m=re.match(r'(2004 source canopy dense verge foliage \d+) (?:branch|leaf|trunk)',name)
    if m:counts[m.group(1)]=counts.get(m.group(1),0)+count
  groups.update(g for g,k in counts.items() if k>=10)
 hidden=[]
 for o in bpy.context.scene.objects:
  if any(o.name.startswith(g+' ')for g in groups):o.hide_render=True;o.hide_viewport=True;hidden.append(o.name)
 bark=material('2004 original inferred slender autumn tree bark',(.095,.064,.043),.88);mats=[material('2004 original modeled small autumn foliage '+str(i),c,.72)for i,c in enumerate(((.090,.078,.024),(.115,.083,.026),(.057,.071,.021),(.137,.103,.037),(.18,.13,.045)))]
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();s=bpy.context.scene
 rng=np.random.default_rng(1203);segs=[];leafV=[];leafF=[];leafM=[];metadata=[]
 for q in Q:
  c=np.array(q['center']);lo=np.array(q['extent'][0]);hi=np.array(q['extent'][1]);i=int(np.argmin(abs(ss-q['station'])));a=c.copy();a[2]=front[i,2]-.10
  hit,l,n,ix,obj,m=s.ray_cast(deps,Vector(a),Vector((0,0,-1)),distance=6);g=float(l.z) if hit else float(front[i,2]-1.5);g=min(g,front[i,2]-.35);a[2]=g
  # The crown's source robust height/extents exist, while root and branches
  # are inferred from that shape and the lower street level.
  top=float(hi[2]+.15);base=float(max(g+1.5,lo[2]-.4));w=np.clip((hi[:2]-lo[:2])*.63,.75,2.1);center=np.r_[c[:2],(top+base)/2];H0=top-g;assert H0>1.5
  p0=a;p1=a+[rng.normal(0,.09),rng.normal(0,.09),H0*.36];p2=p1+[rng.normal(0,.12),rng.normal(0,.12),H0*.25];segs.extend([(p0,p1,.14,.105),(p1,p2,.105,.055)])
  tips=[]
  for j in range(7):
   angle=2*np.pi*j/7+rng.normal(0,.20);direction=np.array([np.cos(angle),np.sin(angle),0]);rr=rng.uniform(.68,1.08);tip=np.r_[center[:2]+direction[:2]*w*rr,top-rng.uniform(.04,.40)];start=p1+(p2-p1)*rng.uniform(.20,.95);mid=(start+tip)/2+direction*.10;segs.extend([(start,mid,rng.uniform(.025,.045),.018),(mid,tip,.018,.006)])
   for k in range(5):
    ang=angle+rng.uniform(-1.3,1.3);d=np.array([np.cos(ang),np.sin(ang),0]);start=mid+(tip-mid)*rng.uniform(.1,.95);end=start+d*rng.uniform(.15,.55)+[0,0,rng.uniform(.08,.38)];end[2]=min(end[2],top+.12);segs.append((start,end,.007,.0025));tips.append(end)
  for tip in tips:
   for j in range(45):
    p=tip+rng.normal(0,[.15,.15,.13]);N=rng.normal(size=3);N/=np.linalg.norm(N);u0=np.cross(N,[0,0,1.]);u0/=max(.001,np.linalg.norm(u0));u1=np.cross(N,u0);ln=rng.uniform(.035,.075);wd=rng.uniform(.015,.032);k=len(leafV);leafV.extend([p-u0*ln/2,p+u1*wd/2,p+u0*ln/2,p-u1*wd/2]);leafF.append([k,k+1,k+2,k+3]);leafM.append(int(rng.integers(0,len(mats))))
  metadata.append(dict(station=q['station'],sourcePoints=q['points'],sourceViews=q['sourceViews'],inferredTrunkHeightAboveLowerGroundM=H0,groundHit=obj.name if hit else None))
 tubes('2004 original source cluster inferred slender branches',segs,bark,8);ob=mesh('2004 original source cluster sparse autumn leaf facets',leafV,leafF,mats[0])
 for m in mats[1:]:ob.data.materials.append(m)
 for p,j in zip(ob.data.polygons,leafM):p.material_index=j
 bpy.context.view_layer.update();return dict(matchedOldTreeGroups=len(groups),hiddenOldObjects=hidden,sourceClusters=metadata,modeledLeaves=len(leafF),limits='Source-supported small tree canopy positions; root/branch/leaf geometry inferred. Old canopy changes only within this candidate, prior global scene preserved.')
