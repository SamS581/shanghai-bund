"""Trial source-informed plaza curb extension on original modeled ground.
No upper walkway or navigation height change; physically shaded unobserved
stone fill + representative low curb, occupancy gaps excluded. Alternate
source height is not claimed surveyed geometry."""
import bpy,numpy as np,json
from pathlib import Path

O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';g=np.load(O/'lower-plaza-curb-extension-audit-private.npz');f=np.load(O/'lower-plaza-curb-fit-private.npz');oldgrid=np.load(O/'lower-plaza-visibility-native-private.npz');s=bpy.context.scene;P=g['xz'];Y=g['groundY'];candidate=g['candidate'];occ=g['occupied'];H,W=candidate.shape
# current physical road area only; preserve objects and small non-ground gaps.
dil=occ.copy();dil[1:]|=occ[:-1];dil[:-1]|=occ[1:];dil[:,1:]|=occ[:,:-1];dil[:,:-1]|=occ[:,1:];eligible=candidate & ~dil;V=np.stack([P[:,:,0],-P[:,:,1],np.nan_to_num(Y,nan=-8.)+.025],axis=2).reshape(-1,3);F=[]
for i in range(H-1):
 for j in range(W-1):
  if not eligible[i:i+2,j:j+2].all() or np.ptp(Y[i:i+2,j:j+2])>.12:continue
  a=i*W+j;F.append((a,a+W,a+W+1,a+1))
F=np.array(F,np.int32);mask,inv=np.unique(F,return_inverse=True);mesh=bpy.data.meshes.new('1992 inferred plaza extension original ground');mesh.from_pydata(V[mask].tolist(),[],inv.reshape(-1,4).tolist());mesh.update()
ob=bpy.data.objects.new('1992 source-informed lower plaza curb extension',mesh);s.collection.objects.link(ob)
# UV continuity with selected actual stone. This is an explicitly inferred
# scanned-material extension, not additional observed source texels.
orig=s.objects['1990 lower plaza calibrated observed surface'];ov=np.array([orig.matrix_world@v.co for v in orig.data.vertices]);ox=ov[:,0].min();oz=(-ov[:,1]).min();theta=np.deg2rad(139);vx=V[mask,0];vz=-V[mask,1];xx=vx-ox;zz=vz-oz
co=np.c_[((xx*np.cos(theta)+zz*np.sin(theta))/1.5),((-xx*np.sin(theta)+zz*np.cos(theta))/1.5)]
q=mesh.uv_layers.new(name='Rotated physical 1.5m scanned pavement')
for i,l in enumerate(mesh.loops):q.data[i].uv=co[l.vertex_index]
x0=oldgrid['gridX'].min();x1=oldgrid['gridX'].max();z0=oldgrid['gridZ'].min();z1=oldgrid['gridZ'].max();co=np.c_[(vx-x0)/(x1-x0),1-(vz-z0)/(z1-z0)]
q=mesh.uv_layers.new(name='Current terrain XZ native atlas')
for i,l in enumerate(mesh.loops):q.data[i].uv=co[l.vertex_index]
m=orig.data.materials[0].copy();m.name='1992 lower plaza inferred physical extension';n=m.node_tree.nodes;L=m.node_tree.links;b=next(v for v in n if v.type=='BSDF_PRINCIPLED');output=next(v for v in n if v.type=='OUTPUT_MATERIAL');L.new(b.outputs[0],output.inputs['Surface']);n['Source-inspired broad variation'].extension='EXTEND'
mesh.materials.append(m)
# Draw a low representative stone curb at the inferred line. Its top shape
# follows current roadway grade, not the unverified higher source plane.
normal=f['normal'];V2=[];F2=[];edge=1
for i in range(H-1):
 if not eligible[i,-2] or not eligible[i+1,-2]:continue
 p0=P[i,-2];p1=P[i+1,-2];y0=Y[i,-2]+.025;y1=Y[i+1,-2]+.025
 # Road side (positive normal), top 0.11m raised. 4cm bevel on lip.
 a0=p0-normal[[0,2]]*.075;a1=p1-normal[[0,2]]*.075;b0=p0+normal[[0,2]]*.085;b1=p1+normal[[0,2]]*.085
 # cross-section front and rear from stone toward roadway
 for p,y in [(a0,y0),(a1,y1),(b1,y1),(b0,y0)]:V2.append((p[0],-p[1],y))
 for p,y in [(a0,y0),(a1,y1),(b1,y1),(b0,y0)]:V2.append((p[0],-p[1],y+.105))
 base=len(V2)-8;F2.extend([tuple(base+j for j in t)for t in [(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
me=bpy.data.meshes.new('1992 inferred low curb strip');me.from_pydata(V2,[],F2);me.update();c=bpy.data.objects.new('1992 source-informed low stone curb',me);s.collection.objects.link(c)
cm=bpy.data.materials.new('1992 worn curb stone');cm.use_nodes=True;b=cm.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.33,.32,.29,1);b.inputs['Roughness'].default_value=.87;me.materials.append(cm)
report={'limits':'Existing model ground height unchanged except 25mm overlay and 105mm representative curb. Training-inferred boundary not surveyed exact; scanned stone extension unobserved. Occupied model-ray cells conservatively excluded. Upper walkway and navigation untouched.','sampledCandidateAreaM2':float(candidate.sum()*.04),'occupiedExcludedAreaM2':float((candidate&~eligible).sum()*.04),'extensionQuads':len(F),'approxExtensionAreaM2':float(len(F)*.04),'curbQuads':len(F2),'sourceFitLengthM':float(np.linalg.norm(f['ends'][1]-f['ends'][0]))}
(O/'lower-plaza-curb-extension-build-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-curb-extension-1992-trial.blend'))
