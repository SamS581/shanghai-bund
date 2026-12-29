"""Source-constrained continuous hedge visual on the observed landward run,
inferred stone seat edge and clipped leaf detail. Outside the walkable deck,
exact width/roots/seat profile not measured. No selected scene overwrite."""
import bpy,numpy as np,json,runpy
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
def build():
 D=json.load(open(R/'original-corridor-sixth-hedge-band-prep-private.json'));V=np.array(D['centers']);U=np.array(D['sides']);H=np.array(D['topHeightsM']);assert len(V)>30 and D['lengthM']<55
 helper=runpy.run_path(str(root/'build_signal_original_corridor_remaining_refined_deck_2004.py'));mesh=helper['mesh'];material=helper['material'];n=len(V);Z=np.array([0.,0.,1.])
 def sweep(name,profile,mat):
  vv=np.asarray([c+x*u+Z*z for c,u,h in zip(V,U,H)for x,z in profile(h)]);m=len(profile(H[0]));F=[[i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j]for i in range(n-1)for j in range(m)];F.extend([list(range(m-1,-1,-1)),list(range((n-1)*m,n*m))]);return mesh(name,vv,F,mat),vv,F
 stone=material('2004 sixth hedge inferred dark granite seat curb',(.17,.18,.16),.78);cap=material('2004 sixth hedge subtle polished seat ledge',(.22,.23,.21),.55)
 # Below deck support skirt is limited to already inferred context terrain.
 sweep('2004 sixth landward hedge inferred stone base',lambda h:[(-.53,-1.45),(.53,-1.45),(.53,.37),(-.53,.37)],stone)
 sweep('2004 sixth landward hedge inferred seat cap',lambda h:[(-.56,.37),(.53,.37),(.53,.45),(-.56,.45)],cap)
 m=material('2004 sixth clipped hedge source-hue physically shaded',(.045,.065,.018),.86);N,L=m.node_tree.nodes,m.node_tree.links;p=N.get('Principled BSDF');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=25;noise.inputs['Detail'].default_value=3.;tex=N.new('ShaderNodeTexCoord');L.new(tex.outputs['Object'],noise.inputs[0]);ramp=N.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.02,.036,.008,1);ramp.color_ramp.elements[1].color=(.075,.095,.028,1);L.new(noise.outputs['Fac'],ramp.inputs[0]);L.new(ramp.outputs[0],p.inputs['Base Color']);bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.28;bump.inputs['Distance'].default_value=.038;L.new(noise.outputs['Fac'],bump.inputs['Height']);L.new(bump.outputs['Normal'],p.inputs['Normal'])
 ob,vv,F=sweep('2004 sixth source-constrained continuous clipped hedge body',lambda h:[(-.37,.45),(-.40,h-.16),(-.29,h),(.29,h),(.40,h-.16),(.38,.45)],m)
 # Geometric leaf silhouettes on exposed front/top/backs; small broadleaf
 # proxies, not individual plants recovered from photos.
 faces=[]
 for f in F[:-2]:faces.extend([[f[0],f[1],f[2]],[f[0],f[2],f[3]]])
 F0=np.array(faces);a=np.cross(vv[F0[:,1]]-vv[F0[:,0]],vv[F0[:,2]]-vv[F0[:,0]]);ar=np.linalg.norm(a,axis=1)*.5;valid=(ar>1e-6)&(vv[F0].mean(1)[:,2]>(V[:,2].min()+.43))
 rng=np.random.default_rng(1252);ix=np.flatnonzero(valid);nl=18000;j=rng.choice(ix,nl,p=ar[ix]/ar[ix].sum());b=rng.uniform(size=(nl,2));rev=b.sum(1)>1;b[rev]=1-b[rev];w=np.c_[1-b.sum(1),b];c=np.sum(vv[F0[j]]*w[:,:,None],axis=1);normal=a[j]/np.linalg.norm(a[j],axis=1,keepdims=True).clip(1e-7)
 # Bias normals to exposed side/top based on the swept hedge profile, with
 # small symmetric wobble; no procedural transparency or emissive noise.
 normal*=rng.choice([-1.,1.],nl,p=[.15,.85])[:,None];x=np.cross(normal,rng.normal(size=(nl,3)));x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1e-7);y=np.cross(normal,x);c+=normal*rng.uniform(.012,.065,nl)[:,None];length=rng.uniform(.045,.11,nl)[:,None];width=length*rng.uniform(.36,.58,nl)[:,None]
 lv=np.stack([c-x*length*.5,c+y*width*.5,c+x*length*.5,c-y*width*.5,c+normal*.007],1).reshape(-1,3);lf=(np.arange(nl)[:,None,None]*5+np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])[None,:,:]).reshape(-1,3)
 leaf=material('2004 sixth hedge original broadleaf proxies',(.055,.078,.018),.65);lo=mesh('2004 sixth hedge inferred leaf triangles',lv,lf.tolist(),leaf);a=lo.data.color_attributes.new(name='Inferred leaf hue',type='FLOAT_COLOR',domain='POINT');tone=rng.uniform(.58,1.52,nl);color=np.repeat(np.c_[tone*.055,tone*.078,tone*.018,np.ones(nl)],5,axis=0).astype(np.float32);a.data.foreach_set('color',color.ravel());nn,ll=leaf.node_tree.nodes,leaf.node_tree.links;v=nn.new('ShaderNodeVertexColor');v.layer_name=a.name;ll.new(v.outputs['Color'],nn.get('Principled BSDF').inputs['Base Color'])
 bpy.context.view_layer.update()
 return dict(lengthM=D['lengthM'],sourceKnots=len(D['knots']),sourceCells=sum(q['sourceCells']for q in D['knots']),explicitLeaves=nl,limits='Source low vegetation depth constrains visible continuous hedge; trimmed hedge, stone seat cap, root and exact widths inferred. Outside original walkable deck; actual independent/clearance test required.')
