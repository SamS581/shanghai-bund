"""Purely scenic twin blue roof shelters and visible static dock platform.
Training-fit roof geometry/colors, approximate visible infill beneath roofs.
No boarding/navigation, construction detail or functioning dock. Actual user
route remains fixed, source image derivatives private."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk'):
    D=json.load(open(R/'southern-canopy-textured-private.json'));s=bpy.context.scene;c=bpy.data.collections.new('2004 source-fitted southern blue canopy scenery');s.collection.children.link(c);C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];route=C[44:89,[0,2]];assert len(D)==2
    def W(v):return (float(v[0]),float(-v[2]),float(v[1]))
    def mat(name,col,rough=.6,metal=0.):
        m=bpy.data.materials.new('2004 south scenic canopy '+name+' '+mode);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal;return m
    white=mat('offwhite frame',(.68,.70,.70),.42,.25);blue=mat('inferred pale blue screening',(.22,.40,.55),.62,.08);red=mat('observed red deck color',(.23,.075,.063),.72);edge=mat('gray platform rim',(.30,.34,.33),.70);dark=mat('below deck inferred appearance',(.09,.10,.10),.65)
    def mesh(name,V,F,M,idx=None,uv=None):
        m=bpy.data.meshes.new(name);m.from_pydata([W(v)for v in V],[],F);m.update();o=bpy.data.objects.new(name,m);c.objects.link(o)
        for a in M:m.materials.append(a)
        if idx is not None:
            for f,k in zip(m.polygons,idx):f.material_index=k
        if uv is not None:
            u=m.uv_layers.new(name='physical source roof UV')
            for f in m.polygons:
                for li in f.loop_indices:u.data[li].uv=uv[m.loops[li].vertex_index]
        return o
    def slab(name,poly,y0,y1,top,side):
        n=len(poly);V=[(x,y,z)for y in (y0,y1)for x,z in poly];F=[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]+[tuple(range(n,n*2))];return mesh(name,V,F,[side,top],[0]*n+[1])
    def tube(name,p,q,r,m):
        p=np.array(p);q=np.array(q);a=q-p;length=np.linalg.norm(a)
        if length<1.e-6:return
        u=np.cross(a,[0,0,1.]);
        if np.linalg.norm(u)<1.e-5:u=np.cross(a,[0,1.,0])
        u/=np.linalg.norm(u);v=np.cross(a,u);v/=np.linalg.norm(v);b=np.linspace(0,2*np.pi,8,endpoint=False);ring=r*(np.cos(b)[:,None]*u+np.sin(b)[:,None]*v);V=np.r_[p+ring,q+ring];F=[(i,(i+1)%8,(i+1)%8+8,i+8)for i in range(8)];return mesh(name,V,F,[m])
    points=[];records=[]
    # The previously modeled adjacent visual dock has an approx -8.13m exterior
    # surface. This new scenic platform height is an explicit visual inference.
    deckY=-8.13;ref=C[82,[0,2]]
    for q in D:
        x,z,y,ln,wd,angle,rise=q['params'];F=np.array([np.cos(angle),np.sin(angle)]);U=np.array([-F[1],F[0]]);p=np.array([x,z]);corners=np.array([p+u*F+v*U for u,v in ((-ln/2,-wd/2),(ln/2,-wd/2),(ln/2,wd/2),(-ln/2,wd/2))]);points.extend(corners);dist=float(np.min(np.linalg.norm(corners[:,None,:]-route[None,:,:],axis=-1)));assert dist>3.5,(q['name'],dist);assert y+rise<-3.6
        m=mat(q['name']+' photo roof',(.30,.47,.58),.48,.08);nt=m.node_tree;P=nt.nodes.get('Principled BSDF');T=nt.nodes.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/q['texture']['file']),check_existing=True);T.image.pack();nt.links.new(T.outputs['Color'],P.inputs['Base Color']);
        X,Y=np.meshgrid(np.linspace(-ln/2,ln/2,15),np.linspace(-wd/2,wd/2,20));XY=p+X[...,None]*F+Y[...,None]*U;Z=y+rise*np.maximum(0,1-(Y/(wd/2))**2)**.8;V=np.stack([XY[...,0],Z,XY[...,1]],-1).reshape(-1,3);faces=[(j*15+i,j*15+i+1,(j+1)*15+i+1,(j+1)*15+i)for j in range(19)for i in range(14)];uv=np.stack([(X+ln/2)/ln,1-(Y+wd/2)/wd],-1).reshape(-1,2);o=mesh('photo-source arched roof '+q['name'],V,faces,[m],uv=uv)
        for f in o.data.polygons:f.use_smooth=True
        # Slim decorative perimeter trim and visible posts; appearance only.
        for v in (-wd/2,wd/2):
            pts=[p+u*F+v*U for u in (-ln/2,ln/2)];tube('white eave visual trim',(pts[0][0],y,pts[0][1]),(pts[1][0],y,pts[1][1]),.035,white)
            for u in (-ln/2,0,ln/2):
                k=p+u*F+v*U;tube('white visual pillar',(k[0],deckY,k[1]),(k[0],y,k[1]),.045,white)
        # Visible blue screening facing shore as photographed, not a passenger area.
        side=1 if (ref-p)@U>0 else -1;v=side*wd/2;P0=p-ln/2*F+v*U;P1=p+ln/2*F+v*U
        mesh('blue scenic screening '+q['name'],[(P0[0],deckY+.05,P0[1]),(P1[0],deckY+.05,P1[1]),(P1[0],y-.45,P1[1]),(P0[0],y-.45,P0[1])],[(0,1,2,3)],[blue])
        records.append(dict(name=q['name'],photoSupportedTexels=q['texture']['corroboratedTexels'],minRouteClearanceM=dist,roofMaxZ=y+rise))
    # Bounded scenic deck underneath both roofs. It is not part of user route,
    # and the shape/height are explicitly inferred from observed platform color
    # and prior adjacent visual exterior height, not a survey.
    P=np.asarray(points);center=P.mean(0);axis0=np.array([np.cos(D[0]['params'][5]),np.sin(D[0]['params'][5])]);axis1=np.array([-axis0[1],axis0[0]]);A=(P-center)@axis0;B=(P-center)@axis1;lo=np.array([A.min()-1.1,B.min()-1.1]);hi=np.array([A.max()+1.1,B.max()+2.0]);poly=np.array([center+x*axis0+y*axis1 for x,y in ((lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1]))]);assert float(np.min(np.linalg.norm(poly[:,None,:]-route[None,:,:],axis=-1)))>2.5;slab('inferred static visual platform under observed canopies',poly,deckY-.65,deckY,red,edge)
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        tube('gray scenic platform perimeter',(a[0],deckY+.03,a[1]),(b[0],deckY+.03,b[1]),.045,edge)
    return dict(canopies=records,appearanceObjects=len(c.objects),visualOnly=True,limits='Source-fit arched blue roofs, inferred underlying static scenic platform/screening. No new walkable space or actual dock systems.')
