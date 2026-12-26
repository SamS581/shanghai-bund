#!/usr/bin/env python3
"""Source-informed 118F window candidate, independent of Blender. Run beside old prototype.
World axes x east, y up, z south. Interior perimeter remains approximate prior mesh.
"""
import numpy as np,json,math
from pathlib import Path
D=Path(__file__).resolve().parent
OLD=D.parent/'shanghai-118f-interior-prototype'/'shanghai-118f-mesh.npz'
o=np.load(OLD); oldv=o['vertices']; oldf=o['triangles']; oldm=o['material_ids']
g=oldv[np.unique(oldf[oldm==4])]
old=np.unique(g[g[:,1]<543][:,[0,2]],axis=0).astype(float)
C=old.mean(0); old=old[np.argsort(np.arctan2(old[:,1]-C[1],old[:,0]-C[0]))]
# Sample existing envelope at 144 approximately uniform arc-length locations.
# Gensler design's 144 panel count and maximum nominal 1.25m in Zone 9;
# exact V-strike index and as-built irregularities remain unknown.
L=np.linalg.norm(np.roll(old,-1,axis=0)-old,axis=1)
S=np.r_[0,np.cumsum(L)]
P=np.stack([np.interp(np.arange(144)*S[-1]/144,S,np.r_[old[:,k],old[0,k]]) for k in range(2)],axis=1)
N=len(P); Y=542.57; TOP=546.82
V=[];F=[];M=[]
# mesh grouping: 0 floor; 1 ceiling; 2 aluminium; 3 rail dark; 4 sealed transmission slab; 
# 5 narrow sill; 6 opaque core; 7 ceiling channels; 8 ceiling perforation material; 9 instrument shells.
def mesh(v,f,m):
    b=len(V); V.extend(v); F.extend([tuple(b+i for i in q) for q in f]);M.extend([m]*len(f))
def pos(xz,y):return np.array([xz[0],y,xz[1]],float)
def cube(p,u,v,w,m):
    # p plus three edge vectors; reverse all faces if necessary
    a=np.array([p,p+u,p+u+v,p+v,p+w,p+u+w,p+u+v+w,p+v+w])
    quads=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    if np.linalg.det(np.stack([u,v,w]))<0:quads=[q[::-1] for q in quads]
    mesh(a,[(a,b,c) for a,b,c,d in quads]+[(a,c,d) for a,b,c,d in quads],m)
def norm(x):
    return x/np.linalg.norm(x)
def ring_offset(points,delta):
    # straight section offset inward using neighboring line intersection
    out=[]
    for i,p in enumerate(points):
        t0=norm(p-points[i-1]);t1=norm(points[(i+1)%len(points)]-p)
        n0=np.array([-t0[1],t0[0]]);n1=np.array([-t1[1],t1[0]])
        n=norm(n0+n1);out.append(p+n*delta/np.dot(n,n0))
    return np.array(out)
def band(a,b,y,h,m):
    # closed wedge sections, shared coincident seams okay, each is watertight
    for i in range(len(a)):
        j=(i+1)%len(a)
        q=np.array([pos(a[i],y),pos(a[j],y),pos(b[j],y),pos(b[i],y),pos(a[i],y+h),pos(a[j],y+h),pos(b[j],y+h),pos(b[i],y+h)])
        faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        # xz ring ccw means bottom normal points +y originally; flip 
        f=[(a,b,c) for a,b,c,d in faces]+[(a,c,d) for a,b,c,d in faces]
        ar=q[np.array(f)];vol=np.sum(np.einsum('ij,ij->i',ar[:,0]-q.mean(0),np.cross(ar[:,1]-q.mean(0),ar[:,2]-q.mean(0))))/6
        if vol<0:f=[q[::-1] for q in f]
        mesh(q,f,m)
# keep ~7.2m public circumference strip, core wall inferred not glazed.
inner=ring_offset(P,7.2)
band(P,inner,Y-.16,.16,0);band(P,inner,TOP,.13,1)
band(inner,ring_offset(P,7.32),Y,TOP-Y,6)
band(P,ring_offset(P,.30),Y,.20,5)
band(P,ring_offset(P,.06),TOP-.09,.09,2)
# thin recessed ceiling strip and panel joint/ribs; perforated finish should be shader, not millions of tiny holes
band(ring_offset(P,.22),ring_offset(P,6.8),TOP-.042,.039,8)
for i in range(N):
    p=P[i];q=P[(i+1)%N];t=norm(q-p); inward=np.array([-t[1],t[0]])
    length=np.linalg.norm(q-p)
    # glazing actual low iron clear, effective 32mm double laminated approximation, no faux secondary curtain.
    # fixed vertical panel within a 1.25m design pitch; no image backgrounds.
    a=p+t*.047
    cube(pos(a,Y+.20),pos(t*(length-.094),0),pos(inward*.032,0),np.array([0,TOP-Y-.29,0]),4)
    # mullion rectangular frame 250mm depth design; 85mm face width estimated from photo.
    # align along tangent for correct deep side reflection.
    tprev=norm(p-P[i-1]); tb=norm(tprev+t); nb=np.array([-tb[1],tb[0]])
    cube(pos(p-tb*.0425,Y+.20),pos(tb*.085,0),pos(nb*.25,0),np.array([0,TOP-Y-.29,0]),2)
    # Dark continuous rectangular handrail, visible attached to frames in 2016 reference.
    cube(pos(p+inward*.30,Y+1.04),pos(t*length,0),pos(inward*.045,0),np.array([0,.045,0]),3)
    cube(pos(p-tb*.025+nb*.16,Y+1.04),pos(tb*.05,0),pos(nb*.16,0),np.array([0,.038,0]),3)
    # one ceiling radial seam at every 3rd panel, panel perforation material across broad ceiling
    if i%3==0:
        r=inner[i]-p
        cube(pos(p+inward*.23-t*.008,TOP-.048),pos(t*.016,0),pos(norm(r)*(np.linalg.norm(r)-.5),0),np.array([0,.007,0]),7)
# Simple freestanding binocular units based on actual north photo. Placement and dimensions are inferred.
# two installations only, avoid inventing all deck fixtures.
def cylinder_z(a,b,r,m,n=20):
    a=np.asarray(a);b=np.asarray(b); axis=norm(b-a)
    h=norm(np.cross(axis,np.array([1,0,0]) if abs(axis[0])<.9 else np.array([0,1,0])))
    k=np.cross(axis,h)
    vv=[a+r*(math.cos(2*math.pi*i/n)*h+math.sin(2*math.pi*i/n)*k) for i in range(n)]+[b+r*(math.cos(2*math.pi*i/n)*h+math.sin(2*math.pi*i/n)*k) for i in range(n)]+[a,b]
    ff=[]
    for i in range(n):
        j=(i+1)%n;ff.extend([(i,j,n+j),(i,n+j,n+i),(2*n,j,i),(2*n+1,n+i,n+j)])
    mesh(vv,ff,m)
for angle in [-np.pi/2, np.pi*0.83]:
    idx=int(np.argmin(np.abs(np.angle(np.exp(1j*(np.arctan2(P[:,1]-C[1],P[:,0]-C[0])-angle))))))
    pp=ring_offset(P,1.05)[idx]; inward=norm(C-pp); tang=np.array([-inward[1],inward[0]])
    cylinder_z(pos(pp,Y),pos(pp,Y+.11),.19,9)
    cylinder_z(pos(pp,Y+.10),pos(pp,Y+1.19),.065,9)
    for shift in [-.075,.075]:
        h=pp+shift*tang
        cylinder_z(pos(h+inward*.11,Y+1.20),pos(h-inward*.20,Y+1.28),.075,9)
VV=np.asarray(V,np.float32);FF=np.asarray(F,np.int32);MM=np.asarray(M,np.int16)
np.savez_compressed(D/'shanghai-118f-single-skin-mesh.npz',vertices=VV,triangles=FF,material_ids=MM)
# navigation centerline offset 3.5m, camera candidates 0.95m inside glass and 4m inside glass.
def nearest(theta):
    return int(np.argmin(np.abs(np.angle(np.exp(1j*(np.arctan2(P[:,1]-C[1],P[:,0]-C[0])-theta))))))
nav=ring_offset(P,3.5)
cams={}
for nm,theta in [('north',-np.pi/2),('east',0),('south',np.pi/2),('west',np.pi),('northwest',-3*np.pi/4)]:
    i=nearest(theta)
    # camera close to mullion bay midpoint, not directly behind it.
    j=(i+1)%N
    for name,offset,look in [('near',.95,-.40),('wide',4.,-.23)]:
        q=ring_offset(P,offset); origin=(q[i]+q[j])/2; target=(P[i]+P[j])/2; d=norm(target-origin)
        cams[nm+'-'+name]={'cameraWorldM':pos(origin,Y+1.65).tolist(),'forwardWorld':norm(pos(d,look)).tolist(),'horizontalFovDeg':76,'panel':i}
# preserve existing camera and add a matched horizontal bearing. 
cams['1555-exact-location']={'cameraWorldM':[1436.959665637347,544.22,435.1740470491617],'forwardWorld':[0,-.14,-.99015],'horizontalFovDeg':76,'note':'match position; prior lens/pitch not in report'}
np.savez_compressed(D/'shanghai-118f-nav-candidate.npz',walk_centerline=nav,walk_floor_y=Y,inner_boundary=inner,outer_boundary=P)
area=lambda a:abs(.5*np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1)))
tri=VV[FF]; aa=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
edge=np.concatenate([FF[:,[0,1]],FF[:,[1,2]],FF[:,[2,0]]])
ed,ct=np.unique(np.sort(edge,axis=1),axis=0,return_counts=True)
L2=np.linalg.norm(np.roll(P,-1,axis=0)-P,axis=1)
report={'status':'experimental geometry only; no actual render or certified survey','coordinateFrame':'world x east y up z south; Blender [x,-z,y]',
'floorY':Y,'ceilingY':TOP,'nominalPublishedElevationM':546,'previousPrototypeFloorDatumPreserved':True,'perimeterM':float(L2.sum()),'panelCount':N,'panelPitchM':[float(L2.min()),float(L2.max())],'walkableRingGrossAreaM2':float(area(P)-area(inner)),'ringWidthM':7.2,'outerBoundsXZ':[P.min(0).tolist(),P.max(0).tolist()],'centerEstimateXZ':C.tolist(),
'publishedDesign':{'source':'https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf','zone9NoInnerCurtain':True,'zone9DesignPanelMaxM':1.25,'designUnitsPerFloor':144,'zone9AluminumMullionDepthM':.25,'outwardReflectance':.12,'note':'2011 design paper, not verified as-built detailed room measurements; V-strike sub-panel offsets omitted.'},
'inferred':{'mullionVisibleFaceM':.085,'glassEffectiveSlabThicknessM':.032,'sillHeightM':.2,'railHeightM':1.04,'glassIOR':1.49,'clearGlassRoughness':.018,'ceilingPerforationPitchM':.027,'ceilingPerforationRadiusM':.004,'scope':'Interior geometry approximates observed 2016 photograph; no exact as-built floor plan or current fixture count; roof lines, floor elevations and perimeter inherited from old model.'},
'materials':{'0':'dark polished stone; roughness .24','1':'ceiling solid backing','2':'satin grey aluminum metalness .85 rough .28','3':'dark rail steel rough .24','4':'clear transmissive low-iron effective slab, IOR 1.49, transmission weight 1, rough .018; not opaque blue material','5':'light-grey tiled sill','6':'opaque estimated central core walls; no second continuous glass facade','7':'ceiling channels','8':'perforated acoustic ceiling dark grey render shader','9':'dark satin binocular pedestal approximations'},
'counts':{'vertices':len(VV),'triangles':len(FF),'nondegenerate':int((aa>1e-8).sum()),'uniqueEdges':len(ed),'closedEdgeCounts':int((ct==2).sum()),'trianglesByMaterial':{str(i):int((MM==i).sum()) for i in np.unique(MM)}},'cameras':cams,
'limits':['Use exactly one glazing skin at observation level. Do NOT retain old ring alongside candidate.','Existing measured upperLandmarks and any Shanghai Tower shell overlapping floor band cause occlusion; clip only Shanghai Tower faces within candidate footprint and floor band, preserve SWFC and Jin Mao. Audit visibility with actual renderer before selection.','Interior high-level floor-height discrepancy between nominal 546m and scene world floorY 542.57 inherited; do not raise candidate arbitrarily without datum audit.','No newly acquired photos embedded, no renderer test.']}
(D/'shanghai-118f-single-skin-public.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ['perimeterM','panelPitchM','walkableRingGrossAreaM2','counts']},indent=2))
assert np.all(aa>1e-8) and np.all(ct==2)
assert L2.max()<1.26 and len(P)==144
