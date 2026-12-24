"""Extend the physical landscaped promenade over the complete reconstructed
path. Existing measured path, pavement, rail and border geometry retained.
Botanical analogues use earlier aerial canopy measurements where compatible;
unmeasured placements and repeated benches are explicitly modeled estimates."""
import bpy, numpy as np, json, math
from pathlib import Path
root=Path.cwd();out=root/'quality-pilot-387'
# Reuse exact measured profile and grade functions, without rerunning population.
prefix=(out/'populate_scene_393.py').read_text().split('# Local synthetic crowd')[0];exec(compile(prefix,'route_profile','exec'))
# Actual full hedge body extends previous 80–294m surface northward.
ma=bpy.data.objects['continuous physical hedge'].data.materials[0]
P=[];F=[];UV=[]
for z in np.arange(-201.5,80.01,.30):
 w=wx(z);y=gy(w,z);h=max(.30,prof('smoothTopHeightM',z))
 points=[(w-.35,y+.23,z),(w-.32,y+h-.07,z),(w-1.55,y+h-.08,z),(w-1.60,y+.22,z)]
 P.extend([B(q) for q in points]);UV.extend([(z/1.8,j/3.) for j in range(4)])
 if len(P)>4:k=len(P)-8;F.extend([(k+j,k+4+j,k+5+j,k+j+1) for j in range(3)])
me=bpy.data.meshes.new('full route hedge skin extension');me.from_pydata(P,[],F);me.update();o=bpy.data.objects.new('continuous physical hedge north extension',me);bpy.context.collection.objects.link(o);me.materials.append(ma);u=me.uv_layers.new(name='UVMap');idx=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',idx);u.data.foreach_set('uv',np.asarray(UV,'f4')[idx].ravel())
# Actual clipped leaf geometry outside the original quality pilot; larger
# spacing than pilot is a declared economy, not a photo surface.
P=[];F=[];colors=[];leafcount=0;materials=[bpy.data.materials['evergreen waxy analog %d'%i] for i in range(6)]
def leaf(c,n):
 global leafcount
 n=np.asarray(n,'f8');n/=np.linalg.norm(n);a=np.cross(n,[0,0,1] if abs(n[2])<.8 else [0,1,0]);a/=np.linalg.norm(a);b=np.cross(n,a);t=rng.uniform(0,2*np.pi);a,b=a*np.cos(t)+b*np.sin(t),-a*np.sin(t)+b*np.cos(t);L=rng.uniform(.06,.105);W=L*rng.uniform(.4,.7);c=np.asarray(c)
 k=len(P);pts=[c-a*L*.5,c-a*L*.2+b*W*.5,c+a*L*.22+b*W*.45,c+a*L*.5,c+a*L*.22-b*W*.45,c-a*L*.2-b*W*.5,c+n*L*.1];P.extend([B(p) for p in pts]);F.extend([(k+i,k+(i+1)%6,k+6) for i in range(6)]);colors.extend([int(rng.integers(6))]*6);leafcount+=1
for lo,hi in [(-201.5,170),(281,294)]:
 for z0 in np.arange(lo,hi,.095):
  w=wx(z0);y=gy(w,z0);h=max(.30,prof('smoothTopHeightM',z0))
  for x0 in np.arange(w-1.49,w-.29,.095):leaf((x0+rng.uniform(-.035,.035),y+h-.045+rng.uniform(-.04,.065),z0+rng.uniform(-.04,.04)),(rng.uniform(-.7,.7),1,rng.uniform(-.7,.7)))
  for h0 in np.arange(.30,max(.32,h-.025),.095):leaf((w-.30+rng.uniform(-.045,.04),y+h0+rng.uniform(-.035,.035),z0+rng.uniform(-.035,.035)),(1,rng.uniform(-.8,.8),rng.uniform(-.8,.8)))
me=bpy.data.meshes.new('outside pilot physical leaf mesh');me.from_pydata(P,[],F);me.update();o=bpy.data.objects.new('measured hedge profile full route leaf extension',me);bpy.context.collection.objects.link(o)
for ma in materials:me.materials.append(ma)
me.polygons.foreach_set('material_index',np.asarray(colors,'i4'))
# Reuse photo-real botanical CC0 analogue; place aerial-observed canopy centroids
# using existing measured positions where the tree does not intrude into walkway.
co=next(x.instance_collection for x in bpy.data.objects if x.name.startswith('roadside botanical tree') and x.instance_collection)
aerial=json.load(open(root/'bund-repo/data/reconstruction/aerial-canopies.json'))['canopies'];accepted=[];skipped=[]
# Source mesh height around 4.8m, approximate radius scaling.
for t in aerial:
 x,z=t['x'],t['z']
 if not -201.5<=z<=294 or x>wx(z)-1.5:skipped.append({'x':x,'z':z});continue
 h=np.clip(t['estimatedHeight'],3,14);base=gy(wx(z),z)-prof('smoothDropM',z)-.10;s=float(h/4.8);radius=float(np.clip(t['radius']/2.3,.65,2.2));new_instance('aerial-supported botanical analogue',co,(x,base,z),(radius,radius,s),float(rng.uniform(0,2*math.pi)));accepted.append({'x':x,'z':z,'heightM':float(h),'aerialSupport':t['canopySupport']})
other=0
for z0 in np.arange(-197,82,10.2):
 z=z0+rng.uniform(-2,2);x=wx(z)-rng.uniform(4.5,8.5)
 if any((x-q['x'])**2+(z-q['z'])**2<8**2 for q in accepted):continue
 y=gy(wx(z),z)-prof('smoothDropM',z)-.10;s=float(rng.uniform(.85,1.55));new_instance('north roadside botanical estimate',co,(x,y,z),(s,s,s),float(rng.uniform(0,2*np.pi)));other+=1
report={'rangeZ':[-201.5,294],'hedgeProfile':'Previously measured west border and grade, procedural evergreen surface and leaves','extensionLeaves':leafcount,'extensionTriangles':len(F),'aerialCanopiesAccepted':accepted,'aerialCanopiesSkipped':skipped,'extraEstimatedTrees':other,'limits':'Aerial canopy centers are earlier calibrated estimates, not survey. Tree and hedge species are botanical analogues; unmeasured placement explicitly inferred.'}
(out/'full-route-398-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'quality-pilot-398-full-route.blend'))
