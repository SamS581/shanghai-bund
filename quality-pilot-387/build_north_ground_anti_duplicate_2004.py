"""Reversible bounded north scenic ground, no buildings or new light."""
import bpy,numpy as np,json
from pathlib import Path
P=Path.cwd()
def build():
 D=json.load((P/'north-ground-anti-duplicate-candidate-private.json').open());rep=D['report']
 assert rep['postClipNativeOverlapM2']<.10 and rep['postClipOutsideSourceLandM2']<.10 and rep['nonmanifoldEdges']==0 and rep['seamMaxAdjustmentM']<=3.5
 V=np.array(D['vertices']);F=D['faces'];assert len(V)==rep['vertices'] and len(F)==rep['faces']
 assert np.min(V[:,1])>=1344-.001 and np.max(V[:,1])<=2800+.001
 # The north-positive geographic source is already native x,y,z.
 name='2004 source-qualified non-duplicate north scenic ground CP1322';assert name not in bpy.data.objects
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],F);mesh.update()
 assert not mesh.validate(verbose=False,clean_customdata=False),'repair requires review'
 assert len(mesh.polygons)==len(F) and all(f.normal.z>.80 for f in mesh.polygons)
 ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
 old=bpy.data.objects['2004 public-map north scenic terrain'];assert not old.hide_render and len(old.data.materials)==1
 m=old.data.materials[0];assert m.name==D['existingTerrainMaterial'][0]['name'];mesh.materials.append(m)
 # Extend existing physical rough land, not a photograph billboard or emitter.
 water=bpy.data.objects['2004 public-map north scenic water'];datum=float((water.matrix_world@water.data.vertices[0].co).z);assert abs(datum+7.303404043)<.001
 directed={(f[k],f[(k+1)%len(f)]):(f[k],f[(k+1)%len(f)] ) for f in F for k in range(len(f))}
 walls=[];W=[]
 for i,j in D['shoreEdges']:
  a,b=(i,j) if (i,j) in directed else (j,i);p,q=V[a],V[b];assert min(p[2],q[2])>datum+.20
  k=len(W);W.extend([p.tolist(),[p[0],p[1],datum-.20],[q[0],q[1],datum-.20],q.tolist()]);walls.append([k,k+1,k+2,k+3])
 if walls:
  wname='2004 source-qualified exact river-boundary rough skirt CP1322';wm=bpy.data.meshes.new(wname);wm.from_pydata(W,[],walls);wm.update();assert not wm.validate(verbose=False,clean_customdata=False)
  wo=bpy.data.objects.new(wname,wm);bpy.context.collection.objects.link(wo)
  existing=bpy.data.objects['2004 public-map north scenic wall'];assert len(existing.data.materials)>=1;wm.materials.append(existing.data.materials[0])
 else:wname=None
 bpy.context.view_layer.update()
 return dict(groundObject=name,groundMaterial=m.name,groundFaces=len(F),groundVertices=len(V),nativeOverlapM2=rep['postClipNativeOverlapM2'],seamMaxM=rep['seamMaxAdjustmentM'],skirtObject=wname,skirtFaces=len(walls),skirtLengthM=rep['exactRiverSkirtLengthM'],limits='Previously qualified approximate map/DSM ground, exact existing terrain exclusion; physical continuation using existing non-emissive rough material. Only actual mapped river boundary receives inferred vertical wall; no building, crop cliff, light or water optical edits.')
