"""Physical source-positioned foliage surface cells. Leaf shape, twig and
unobserved interiors are inferred, not a complete tree scan. Reversible
replacement of only overlapping old generic leaf groups."""
import bpy,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
    D=np.load(R/'original-corridor-third-canopy-colored-voxels-private.npz');V=D['world'];rgb=D['color'].astype(float)/255;valid=D['supported'];assert len(V)>10000
    rng=np.random.default_rng(1213);lo=V.min(0);hi=V.max(0);hidden=[]
    for o in list(bpy.context.scene.objects):
        if o.type!='MESH' or not o.name.startswith('2004 source canopy dense verge foliage'):continue
        box=np.array([list(o.matrix_world@Vector(q))for q in o.bound_box]);a=box.min(0);b=box.max(0)
        if np.any(b[:2]<lo[:2]) or np.any(a[:2]>hi[:2]):continue
        near=np.all((V>=a-.7)&(V<=b+.7),axis=1)
        if near.sum()>=100 and np.all(a[:2]>=lo[:2]-2.0) and np.all(b[:2]<=hi[:2]+2.0):
            o.hide_render=True;o.hide_set(True);hidden.append(o.name)
    # Actual stationary leaf cells, each represented by eight to fifteen
    # small varying, bent opaque leaf facets. No photographic cutouts.
    colors=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    colors=np.clip(colors*1.6,.001,.55)
    verts=[];faces=[];vertexColors=[]
    for i,p in enumerate(V):
        for j in range(10):
            pt=p+rng.normal(0,.085,3);d=rng.normal(size=3);d/=np.linalg.norm(d)
            n=rng.normal(size=3);n-=d*(n@d);n/=max(np.linalg.norm(n),1e-6);b=np.cross(d,n);length=rng.uniform(.09,.17);width=rng.uniform(.045,.085)
            k=len(verts);verts.extend([pt-d*length*.5,pt-d*length*.13+b*width*.5,pt+d*length*.5,pt-d*length*.13-b*width*.5,pt+n*.013]);faces.extend([[k,k+1,k+4],[k+1,k+2,k+4],[k+2,k+3,k+4],[k+3,k,k+4]])
            col=np.clip(colors[i]*rng.uniform(.68,1.35),.001,1);vertexColors.extend([tuple(col)+(1.,)]*5)
    mesh=bpy.data.meshes.new('2004 third real source foliage cell leaf mesh');mesh.from_pydata(np.asarray(verts,np.float32).tolist(),[],faces);mesh.update();o=bpy.data.objects.new(mesh.name,mesh);bpy.context.collection.objects.link(o)
    at=mesh.color_attributes.new(name='Source foliage appearance',type='FLOAT_COLOR',domain='POINT');at.data.foreach_set('color',np.asarray(vertexColors,np.float32).ravel())
    m=bpy.data.materials.new('2004 third source foliage physical leaf material');m.use_nodes=True;nt=m.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.73;A=N.new('ShaderNodeVertexColor');A.layer_name=at.name;L.new(A.outputs['Color'],p.inputs['Base Color']);mesh.materials.append(m)
    bpy.context.view_layer.update()
    return dict(corroboratedCells=len(V),corroboratedColorCells=int(valid.sum()),modeledLeaves=len(verts)//5,leafFaces=len(faces),oldOverlappingGroupsHidden=hidden,limits='Source-located vegetation cells and observed dusk colors; individual leaves modeled, interior and branches not claimed measured. No global scene replacement.')
