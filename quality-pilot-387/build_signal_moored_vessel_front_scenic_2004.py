"""Visual-only scenic sightseeing vessel hypothesis, based on independently
checked source landmarks. No propulsion, structural engineering, controls,
boarding, functional systems or navigable vessel. Original remains retained
and is hidden for comparison. Photographic decorative material private."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk'):
    D=json.load(open(R/'moored-vessel-south-front-landmark-fit-private.json'))
    for k in ('bowTip','deckFrontOuter','bridgeApex','windowLower','roundCenter'):assert D[k]['reserveMedian']<8
    # The observed round applique sits on the landward fascia. Its transverse
    # offset is estimated by the prior decorative actor width, not surveyed.
    s=np.array(D['roundCenter']['point']);b=np.array(D['bowTip']['point']);diff=(b-s)[[0,2]];theta=np.arctan2(diff[1],diff[0])+np.arcsin(3.575/np.linalg.norm(diff));A=np.array([np.cos(theta),np.sin(theta)]);N=np.array([-A[1],A[0]]);O=s[[0,2]]-3.575*N;L=float(np.linalg.norm(diff)**2-3.575**2)**.5
    old=bpy.data.objects['1691 observed moored sightseeing vessel visual-only'];assert not old.hide_render;old.hide_render=True
    scene=bpy.context.scene;c=bpy.data.collections.new('2004 source-fitted static vessel scenic trial');scene.collection.children.link(c)
    def W(v):
        x,y,z=v;p=O+x*A+z*N;return (float(p[0]),float(-p[1]),float(y))
    def mat(name,col,rough=.45,met=.0,em=0.):
        m=bpy.data.materials.new('2004 vessel '+name+' '+mode);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=met
        if em:p.inputs['Emission Color'].default_value=(*col,1);p.inputs['Emission Strength'].default_value=em
        return m
    white=mat('offwhite painted hull',(.63,.67,.67),.4,.09);navy=mat('navy lower hull',(.017,.039,.065),.5,.04);stripe=mat('dark blue decorative',(.025,.10,.17),.45,.12);glass=mat('smoky blue glazing',(.035,.075,.09),.18,.32,.045 if mode=='night' else 0);glassRoof=mat('greenish roof glazing',(.12,.22,.20),.22,.16);frame=mat('painted pale frame',(.75,.77,.71),.37,.17);rail=mat('brushed steel scenic rail',(.42,.46,.44),.31,.48);deck=mat('weathered deck',(.30,.24,.18),.76,.0);warm=mat('warm deck trim',(.68,.53,.27),.44,.2,.9 if mode!='day' else 0);red=mat('red scenic decorative marker',(.34,.026,.018),.55,.1)
    am=bpy.data.materials.new('2004 vessel source fascia '+mode);am.use_nodes=True;nt=am.node_tree;p=nt.nodes.get('Principled BSDF');p.inputs['Roughness'].default_value=.55;im=bpy.data.images.load(str(R/'moored-vessel-fascia-native-albedo-private.png'),check_existing=True);im.pack();tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;nt.links.new(tex.outputs['Color'],p.inputs['Base Color']);p.inputs['Emission Strength'].default_value=.2 if mode!='day' else 0;nt.links.new(tex.outputs['Color'],p.inputs['Emission Color'])
    def mesh(name,V,F,M,idx=None,uv=None):
        m=bpy.data.meshes.new(name);m.from_pydata([W(v)for v in V],[],F);m.update();o=bpy.data.objects.new(name,m);c.objects.link(o)
        for x in M:m.materials.append(x)
        if idx is not None:
            for f,k in zip(m.polygons,idx):f.material_index=k
        if uv is not None:
            u=m.uv_layers.new(name='physical source fascia UV')
            for f in m.polygons:
                for li in f.loop_indices:u.data[li].uv=uv[m.loops[li].vertex_index]
        return o
    def box(name,x0,x1,y0,y1,z0,z1,m):
        return mesh(name,[(x,y,z)for z in (z0,z1)for y in (y0,y1)for x in (x0,x1)],[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],[m])
    # Compound curved ship-like silhouette, appearance only. Cross-sections
    # close into the observed pointed bow. They are artistic exterior skin,
    # not construction sections or hydrodynamic geometry.
    xs=np.array([-3.5,-3.,-2.,0,4,9,14,18,21.,23.,24.4,L]);half=np.array([1.3,2.7,3.35,3.55,3.65,3.66,3.59,3.45,3.0,2.35,1.3,.04]);outline=np.r_[np.c_[xs,half],np.c_[xs[::-1],-half[::-1]]];n=len(outline);ys=(-10.8,-10.0,-9.62,-9.15);sc=(.74,.94,.98,1.);V=[(x,y,z*k)for y,k in zip(ys,sc)for x,z in outline];F=[];I=[]
    for j in range(len(ys)-1):
        for i in range(n):F.append((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i));I.append(0 if j==0 else 1 if j==1 else 2)
    F.append(tuple(range((len(ys)-1)*n,len(ys)*n)));I.append(3);hull=mesh('source-fitted curved scenic silhouette',V,F,[navy,stripe,white,deck],I)
    # Lower cabin side: separated reflective dark window insets and painted
    # vertical pillars, with the landmark-fitted raked front window.
    cabin=mesh('scenic lower raked cabin shell',[(-2.2,-9.12,-2.75),(21.99,-9.12,-2.0),(21.99,-7.95,-1.93),(20.61,-6.51,-1.77),(-2.2,-6.51,-2.75),(-2.2,-9.12,2.75),(21.99,-9.12,2.0),(21.99,-7.95,1.93),(20.61,-6.51,1.77),(-2.2,-6.51,2.75)],[(0,1,2,3,4),(5,9,8,7,6),(0,5,6,1),(4,3,8,9),(0,4,9,5),(1,6,7,2),(2,7,8,3)],[white,glass],[0,0,0,0,0,0,1])
    for side in (-1,1):
        z=side*2.79
        for i,x in enumerate(np.linspace(-.9,18.3,12)):
            box('scenic dark side window',x,x+1.40,-8.60,-6.86,min(z,z+side*.025),max(z,z+side*.025),glass)
        box('upper pale cabin trim',-2,20.2,-6.75,-6.49,min(z,z+side*.045),max(z,z+side*.045),frame)
        # Side decorative fascia above cabin window: private source atlas.
        z=side*3.575;V=[(-2.5,-6.09,z),(17.2,-6.09,z),(17.2,-4.71,z),(-2.5,-4.71,z)];F=[(0,1,2,3)];mesh('photo decorative fascia' if side==1 else 'inferred white opposite fascia',V,F,[am if side==1 else white],uv=[(0,0),(1,0),(1,1),(0,1)])
        box('upper deck fascia front continuation',17.2,20.55,-6.07,-4.78,min(z,z+side*.055),max(z,z+side*.055),white)
    # Upper scenic deck, observed roof corner and estimated glazing canopy.
    topRing=[(-3.15,-3.35),(-1.5,-3.58),(17.6,-3.58),(20.56,-3.13),(20.7,-2.72),(20.7,2.72),(20.56,3.13),(17.6,3.58),(-1.5,3.58),(-3.15,3.35)]
    V=[(x,-5.07,z)for x,z in topRing]+[(x,-4.83,z)for x,z in topRing];k=len(topRing);F=[(i,(i+1)%k,(i+1)%k+k,i+k)for i in range(k)]+[tuple(range(k,k*2))];mesh('scenic upper deck',V,F,[white,deck],[0]*k+[1])
    # Rounded glass canopy, with inferred pale perimeter frame.
    for i,x in enumerate(np.linspace(4.5,14.4,8)):box('glazed crown narrow panel',x,x+1.25,-3.91,-3.54,-2.7,2.7,glassRoof)
    box('canopy frame side',4.4,15.72,-4.03,-3.48,-2.78,-2.68,frame);box('canopy frame side',4.4,15.72,-4.03,-3.48,2.68,2.78,frame)
    # Rail silhouettes and color accents. No functional marine components.
    def tube(name,p,q,r,m):
        p=np.array(p);q=np.array(q);a=q-p;length=np.linalg.norm(a)
        if length<1.e-6:return
        u=np.cross(a,[0,0,1.]);
        if np.linalg.norm(u)<1.e-5:u=np.cross(a,[0,1.,0])
        u/=np.linalg.norm(u);v=np.cross(a,u);v/=np.linalg.norm(v);b=np.linspace(0,2*np.pi,8,endpoint=False);ring=r*(np.cos(b)[:,None]*u+np.sin(b)[:,None]*v);V=np.r_[p+ring,q+ring];F=[(i,(i+1)%8,(i+1)%8+8,i+8)for i in range(8)];return mesh(name,V,F,[m])
    for z in (-3.4,3.4):
        for x in np.linspace(-2.8,20.25,22):tube('scenic upper rail post',(x,-4.81,z),(x,-3.98,z),.026,rail)
        tube('scenic upper rail',(-2.8,-3.98,z),(20.25,-3.98,z),.028,warm);tube('scenic upper midrail',(-2.8,-4.40,z),(20.25,-4.40,z),.022,rail)
    for i in range(2,len(xs)-1):
        for side in (-1,1):
            p=(xs[i],-8.42,side*half[i]*.95);q=(xs[i+1],-8.42,side*half[i+1]*.95);tube('scenic lower deck rail',p,q,.032,rail);tube('scenic post',(p[0],-9.15,p[2]),p,.025,rail)
    # Painted graphic strokes on visual bow deck from source, not functional.
    for x in np.linspace(21.3,L-1.,7):
        zmax=max(.2,np.interp(x,xs,half)*.88);mesh('painted blue bow stripe',[(x,-9.14,-zmax),(x+.10,-9.14,-zmax),(x+.52,-9.14,zmax),(x+.42,-9.14,zmax)],[(0,1,2,3)],[stripe])
    for side in (-1,1):
        for x in (5.,7.,9.):box('red decorative dockside color accent',x-.09,x+.09,-8.95,-8.55,side*3.38-.12,side*3.38+.12,red)
    return dict(observedLandmarkCount=5,maximumObservedReserveMedianPx=max(D[k]['reserveMedian']for k in ('bowTip','deckFrontOuter','bridgeApex','windowLower','roundCenter')),shapeObjects=len(c.objects),visualOnly=True,limits='Scenic external appearance hypothesis inferred from source landmarks; approximate pose, no operational vessel, no new walkable space.')
