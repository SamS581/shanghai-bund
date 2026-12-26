"""Actual observed landward stair opening near the Bund Gutzlaff Signal Tower.
Geometry split into source-constrained guard/upper notch and visibly inferred descent.
Do not treat the descent or street connection as validated or construction CAD."""
from pathlib import Path
import json,math,sys,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'ferry-boarding-connection-prototype-1555'))
from build import Mesh,xyz,unit,norm,inside,O
D=json.load(open(P/'stair-anchors-aggregate-public.json'))
Q={k:np.array(v['worldXYZ'])for k,v in D['anchors'].items()}
A=Q['north_near_guard_top'];B=Q['south_near_guard_corner'];C=Q['south_far_guard_corner'];AB=Q['north_near_curb_base']
L=norm((B-A)[[0,2]]);U=unit((B-A)[[0,2]]);V=np.array([-U[1],U[0]]);W=float((C-B)[[0,2]]@V)
# End guard is mildly skew; preserve its actual two anchors rather than
# replacing the far point with a synthetic rectangle.
SH=float((C-B)[[0,2]]@U)
Nfar=xyz(A[[0,2]]+V*W,A[1]) # inferred fourth corner, not measured
HEIGHT=float(A[1]-AB[1])
def xy(s,t,y=None):
    p=A[[0,2]]+U*s+V*t
    return xyz(p,floor(s) if y is None else y)
def floor(s):return float(AB[1]+(B[1]-A[1])*np.clip(s/L,0,1))
def local(q):d=q[[0,2]]-A[[0,2]];return np.array([d@U,d@V])
OPEN=np.array([[0.,0.],[L,0.],[L+SH,W],[0.,W]])
# Source-constrained extent measured from top rail centers, not net clear width.
MATS={'stone':(.59,.58,.55),'darkMetal':(.042,.048,.05),'cable':(.19,.20,.21),'grout':(.25,.25,.24),'paving':(.53,.52,.50),'inferredStone':(.56,.55,.52),'inferredLower':(.43,.43,.41)}
def write(m,file):
    m.write(P/file)
    p=P/file;p.write_text(p.read_text().replace('mtllib berth.mtl','mtllib stair.mtl'))
def guard(M,name,a,b,abase,bbase,posts):
    # Actual anchor line at top. Curbs, cap thickness, rod diameters,
    # lower heights and post spacing visually inferred (not dimensional evidence).
    M.beam(name+'_top',a,b,.075,.06,'darkMetal')
    M.beam(name+'_curb',abase+[0,.095,0],bbase+[0,.095,0],.27,.19,'stone')
    for k in range(1,7):
        f=(k/7)*.72+.23
        M.beam(name+'_wire',abase*(1-f)+a*f,bbase*(1-f)+b*f,.014,.014,'cable')
    for k in np.linspace(0,1,posts):
        top=(1-k)*a+k*b;bottom=(1-k)*abase+k*bbase
        M.beam(name+'_post',bottom+[0,.15,0],bottom*.43+top*.57,.075,.055,'darkMetal')
        M.beam(name+'_post_bend',bottom*.43+top*.57,top,.063,.05,'darkMetal')
def local_poly(coords):
    return np.array([xy(s,t)[[0,2]]for s,t in coords])
def step_slab(M,name,s0,s1,t0,t1,y,mat):
    # SOLID only within footprint; walk surface y independent of floor(s).
    p=local_poly([[s0,t0],[s1,t0],[s1,t1],[s0,t1]])
    M.slab(name,p,y,.17,mat)
def stone_face(M,name,s0,s1,t0,t1,y0,y1,mat):
    # Wall block; independent material, no photo.
    p=local_poly([[s0,t0],[s1,t0],[s1,t1],[s0,t1]])
    M.slab(name,p,y1,y1-y0,mat)
def verify(M,route):
    # Existence of opening in the authored topology only. Never validates
    # actual upper promenade mesh or flight clearance beyond this candidate.
    tests=0;boundary=0;clear=0
    for a,b in zip(route,route[1:]):
        a=np.array(a);b=np.array(b)
        for r in np.linspace(0,1,101):
            q=a+(b-a)*r;tests+=1
            if q[0]>=0:
                for d in [-.675,0.,.675]:
                    pp=q+[0,d]
                    assert inside(pp,OPEN)
                    assert pp[1]>.30 and pp[1]<W-.30
                    assert pp[0]<L+SH-.3
                    clear+=1
            else:
                # Outside the opening north of its guard-end: pass around it,
                # not through the preserved riverward guard segment.
                assert q[0]<=0;boundary+=1
    # Verify any inferred stair or lower-plaza vertex lies within opening;
    # no patch covers or crosses preserved near/south upper guards.
    for name,mat,indices in M.f:
        if name.startswith(('stair_tread','stair_sidewall','lower_landing')):
            for idx in indices:
                vv=local(np.asarray(M.v[idx-1]));assert inside(vv,OPEN), (name,vv)
    return {'routeCenterlineSamples':tests,'openingLateralSupportSamples':clear,'northApproachSamples':boundary}
def main():
    with open(P/'stair.mtl','w')as f:
        for name,c in MATS.items():f.write(f'newmtl {name}\nKd {c[0]} {c[1]} {c[2]}\nKs .1 .1 .1\nNs 35\n')
    S=Mesh()
    # Preserve exact source-constrained top guard endpoints. South far base
    # is estimated from locally observed height, not a separately surveyed base.
    Bb=B-[0,HEIGHT,0];Cb=C-[0,HEIGHT,0]
    guard(S,'observed_near_guard',A,B,AB,Bb,8)
    guard(S,'observed_south_end_guard',B,C,Bb,Cb,4)
    write(S,'source-constrained-guard.obj')
    # Upper deck masking patch only: a 1.3m strip on the existing promenade
    # side (not a broad replacement) and a short north approach landing.
    # This geometry should not be overlaid onto an existing deck without
    # removing the overlapping source patch. Extents beyond opening inferred.
    Umesh=Mesh()
    step_slab(Umesh,'upper_preserved_near_strip',-1.5,L,-1.3,0,floor(0),'paving')
    step_slab(Umesh,'upper_north_approach',-1.5,0,0,W,floor(0),'paving')
    write(Umesh,'upper-notch-context-inferred.obj')
    # Descending flight visible at north end; exact stair count, pitch,
    # tread run and lower landing hidden. Build a SEPARATE proxy that uses
    # measured opening width and length and the explicitly uncertain lower
    # plaza level. It must remain disabled until further measured evidence.
    T=Mesh()
    lower=float(Q['lower_plaza_far_tile_corner_uncertain'][1])
    high=floor(0);drop=high-lower
    assert drop>0
    # Nominal engineering step height is a modeling input, not a measurement.
    # Flight run is bounded to 55% of measured opening length; not an
    # observed stair endpoint. This makes the candidate adjustable.
    RUN=.55*L;N=max(1,round(drop/.17));rise=drop/N
    for j in range(N):
        s0=j*RUN/N;s1=(j+1)*RUN/N;y=high-(j+1)*rise
        step_slab(T,'stair_tread',s0,s1,.32,W-.32,y,'inferredStone')
        # Real riser face to previous walking surface.
        prev=high-j*rise
        stone_face(T,'stair_tread_riser',s0,s0+.025,.32,W-.32,y-.02,prev,'inferredStone')
        # Visibly present far-side sloping stone cheek; exact profile unobserved.
        stone_face(T,'stair_sidewall',s0,s1,W-.32,W-.08,y-.17,y+.62,'inferredStone')
    end=L+SH-.35
    step_slab(T,'lower_landing',RUN,end,.32,W-.32,lower,'inferredLower')
    # Flight envelope entirely within opening and reaches lower placeholder;
    # route goes around the north guard end, not through its face.
    route=[[-1.45,-.8],[-1.45,W/2],[0,W/2],[RUN,W/2],[end-.15,W/2]]
    tests=verify(T,route)
    write(T,'unselected-descent-proxy.obj')
    result={'title':__doc__,'sourceAnchors':D['anchors'],'sourceCalibration':D['cameraCalibration'],'originWGS84':O,
     'selectedGeometryScope':'near/south guard-top points and north curb-base selected as source-constrained; exact structural profile not surveyed',
     'measuredCandidateDimensions':{'nearGuardTopHorizontalSpanM':float(L),'southEndGuardTopSpanM':float(norm((C-B)[[0,2]])),'projectedOpeningWidthAtSouthM':W,'southEndShearM':SH,'northTopToCurbBaseHeightDifferenceM':HEIGHT},
     'notMeasured':['north-far fourth corner','net width between exact inner wall faces','complete tread count, rise/run, lower plaza elevation at stair foot','upper deck connection to public ferry terminal doorway'],
     'openingLocalS_T':OPEN.tolist(),'frameOriginXYZ':A.tolist(),'longitudinalDirectionXZ':U.tolist(),'landwardDirectionXZ':V.tolist(),
     'northFarInferredXYZ':Nfar.tolist(),'geometryFiles':{'source-constrained-guard.obj':[len(S.v),len(S.f)],'upper-notch-context-inferred.obj':[len(Umesh.v),len(Umesh.f)],'unselected-descent-proxy.obj':[len(T.v),len(T.f)]},
     'unselectedProxyParameters':{'status':'disabled until further evidence','upperFloorYFromCurbCandidate':float(high),'lowerFloorYFromUncertainDistantTile':lower,'nominalDropM':drop,'nominalRunM':RUN,'nominalStepCount':N,'nominalStepRiserM':rise,'routeLocalST':route},
     'validation':tests,'limits':'Test ensures authored descending geometry lies wholly within the plan opening, and candidate path only passes from the north opening, not near/south guarded perimeter. Does NOT validate collision against external existing promenade mesh, actual stair count/level, accessibility or continuous lower street sidewalk access to ferry. Upper context strip is a separate patch needing cutout integration. No render or photorealism claim.'}
    (P/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k]for k in ['measuredCandidateDimensions','geometryFiles','validation','unselectedProxyParameters']},indent=2))
if __name__=='__main__':main()
