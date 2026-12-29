"""Rounded mature shrub candidate at the corroborated low vegetation clusters.
Explicit densely modeled irregular leaves on bounded inferred crown volumes;
no photographic billboard, exact species, or claimed observed shrub interior."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-third-shrub-volumes-private.json'));assert len(D)>=8;rng=np.random.default_rng(1225)
 verts=[];faces=[];colors=[];n=6000
 for d in D:
  origin=np.r_[d['centerXY'],d['groundZ']+d['heightM']*.53];a=np.r_[d['along'],0.];w=np.r_[d['west'],0.];Z=np.array([0.,0.,1.]);axes=np.array([a,w,Z]);rx,ry=d['radiiM'];rz=d['heightM']*.50
  xyz=rng.normal(size=(n,3));xyz/=np.linalg.norm(xyz,axis=1,keepdims=True);rho=rng.uniform(.67,1.03,n);rough=1+.075*np.sin(8*xyz[:,0]+4*xyz[:,2])*np.cos(6*xyz[:,1]);p=origin+(xyz*rho[:,None]*rough[:,None]*np.array([rx,ry,rz]))@axes
  # Explicit foliage shape with bunched irregular three-dimensional directions.
  direction=rng.normal(size=(n,3));direction/=np.linalg.norm(direction,axis=1,keepdims=True);normal=rng.normal(size=(n,3));normal-=direction*(direction*normal).sum(1)[:,None];normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-5);cross=np.cross(direction,normal)
  length=rng.uniform(.07,.145,n)[:,None];width=rng.uniform(.035,.072,n)[:,None]
  vv=np.stack([p-direction*length*.52,p-direction*length*.09+cross*width*.49,p+direction*length*.48,p-direction*length*.09-cross*width*.49,p+normal*.012],1).reshape(-1,3)
  base=sum(len(v)for v in verts);F=base+np.arange(n)[:,None,None]*5+np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])[None,:,:];verts.append(vv);faces.append(F.reshape(-1,3))
  srgb=np.asarray(d['colorSRGB']);linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4);variation=rng.uniform(.75,2.1,n)[:,None];rgb=np.clip(linear*variation*1.85,.002,.55);colors.append(np.repeat(np.c_[rgb,np.ones(n)],5,axis=0))
 V=np.concatenate(verts);F=np.concatenate(faces);col=np.concatenate(colors);mesh=bpy.data.meshes.new('2004 third inferred shrub leaf volume mesh');mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update();o=bpy.data.objects.new(mesh.name,mesh);bpy.context.collection.objects.link(o)
 ca=mesh.color_attributes.new(name='Source-derived shrub palette',type='FLOAT_COLOR',domain='POINT');ca.data.foreach_set('color',col.astype(np.float32).ravel());mat=bpy.data.materials.new('2004 third inferred matte dense shrub leaf shading');mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;pr=N.get('Principled BSDF');pr.inputs['Roughness'].default_value=.68;at=N.new('ShaderNodeVertexColor');at.layer_name=ca.name;L.new(at.outputs['Color'],pr.inputs['Base Color']);L.new(at.outputs['Color'],pr.inputs['Emission Color']);pr.inputs['Emission Strength'].default_value=.035;mesh.materials.append(mat)
 bpy.context.view_layer.update();return dict(modeledShrubVolumes=len(D),explicitLeaves=n*len(D),triangles=len(F),supportedCells=sum(d['sourceCells']for d in D),limits='Bounded rounded approximate volumes around actual source points, independent leaf geometry modeled from source palette. No continuous hedge where source points absent.')
