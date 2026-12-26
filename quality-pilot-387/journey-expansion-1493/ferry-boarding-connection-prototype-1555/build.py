"""Geometry-only berth connection prototype; OSM plan as reference, not a 2026 survey.
Uses the shared journey X-east, Y-up, Z-south frame and the independent CP744 ferry model.
No copied visual materials. No ship engineering or accessibility certification."""
from pathlib import Path
import json, math, xml.etree.ElementTree as ET
import numpy as np
P=Path(__file__).resolve().parent
ROOT=P.parent
MAP=json.loads((ROOT/'journey-map-plan-1493-public.json').read_text())
O=MAP['originWGS84']
ROOTXML=ET.parse(ROOT/'map/journey-corridor.osm').getroot()
NODE={n.get('id'):np.array([(float(n.get('lon'))-O['lon'])*O['metersPerDegLon'],(O['lat']-float(n.get('lat')))*O['metersPerDegLat']]) for n in ROOTXML.findall('node')}
WAY={w.get('id'):[n.get('ref') for n in w.findall('nd')] for w in ROOTXML.findall('way')}
FERRY=json.loads((ROOT/'ferry11-physical-1528/ferry11-1528-public.json').read_text())
DECK=.84 # ferry model's authored deck, not measured freeboard
PIVOT_Y=2.0 # synthetic local datum; actual vertical alignment to existing geometry pending
BRIDGE_WIDTH=2.4
WALK_MARGIN=.35
GATE_WIDTH=1.7 # provisional, CP744 model lower route width 1.35
TIDES=np.linspace(-1.5,1.5,31) # arbitrary validation envelope, not Huangpu tide record
def unit(v): return v/np.linalg.norm(v)
def norm(v): return np.linalg.norm(v)
def xyz(p,y): return np.array([p[0],y,p[1]])
def xz(p): return p[[0,2]]
def cross2(a,b):return float(a[0]*b[1]-a[1]*b[0])
def signed_area(p): return sum(cross2(p[i],p[(i+1)%len(p)]) for i in range(len(p)))/2
def clip(poly, fn):
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        va,vb=fn(a),fn(b)
        if va>=0: out.append(a)
        if (va>=0)!=(vb>=0): out.append(a+(b-a)*va/(va-vb))
    return np.asarray(out)
def inside(p,poly):
    # includes boundaries; used only to audit planar mapping containment.
    hit=False
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        v=b-a; t=np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-15),0,1)
        if norm(p-(a+t*v))<1e-6: return True
        if (a[1]>p[1])!=(b[1]>p[1]) and p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]:hit=not hit
    return hit
def triangles(poly):
    # Ear clipping for simple polygon; remove nearly collinear vertices first.
    p=list(range(len(poly))); out=[]
    if signed_area(poly)<0:p.reverse()
    def cross(a,b,c): return cross2(b-a,c-a)
    while len(p)>3:
        for j,b in enumerate(p):
            a,c=p[j-1],p[(j+1)%len(p)]
            cr=cross(poly[a],poly[b],poly[c])
            if abs(cr)<1e-8: p.pop(j);break
            if cr<0:continue
            if any(q not in (a,b,c) and min(cross(poly[a],poly[b],poly[q]),cross(poly[b],poly[c],poly[q]),cross(poly[c],poly[a],poly[q]))>1e-8 for q in p):continue
            out.append((a,b,c));p.pop(j);break
        else: raise RuntimeError('non-simple polygon')
    out.append(tuple(p));return out
class Mesh:
    def __init__(self): self.v=[]; self.f=[]
    def part(self,name,material,v,f):
        i=len(self.v);self.v.extend(v);self.f.extend((name,material,tuple(i+j+1 for j in q))for q in f)
    def slab(self,name,p,y,thick,mat):
        n=len(p);tt=triangles(p)
        v=[xyz(q,y-thick)for q in p]+[xyz(q,y)for q in p]
        f=[tuple(i for i in t)for t in tt]+[tuple(n+i for i in reversed(t))for t in tt]
        f += [(i,i+n,(i+1)%n+n,(i+1)%n)for i in range(n)]
        self.part(name,mat,v,f)
    def beam(self,name,a,b,w,h,mat):
        # Oriented rectangular beam with local vertical normal.
        d=b-a; u=unit(d); v=unit(np.array([-u[2],0,u[0]])) if norm(u[[0,2]])>1e-9 else np.array([1.,0.,0.])
        q=np.cross(v,u);v*=w/2;q*=h/2
        vv=[p+s*v+t*q for p in (a,b)for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        self.part(name,mat,vv,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    def rail(self,name,a,b,h=1.1):
        up=np.array([0,h,0])
        for level in [.5,1.0]:self.beam(name,a+up*level,b+up*level,.045,.045,'rail')
        n=max(1,math.ceil(norm(b-a)/1.5))
        for i in range(n+1):
            p=a+(b-a)*i/n;self.beam(name,p,p+up,.05,.05,'rail')
    def write(self,path):
        with open(path,'w') as f:
            f.write('mtllib berth.mtl\n# geometry-only authored prototype; shared X east Y up Z south\n')
            for v in self.v:f.write('v %.7f %.7f %.7f\n'%tuple(v))
            prev=None
            for name,m,indices in self.f:
                if (name,m)!=prev:f.write(f'g {name}\nusemtl {m}\n');prev=(name,m)
                f.write('f '+' '.join(map(str,indices))+'\n')
    def material(self):return len(self.v),len(self.f)
class Berth:
    def __init__(self,name,stop,shore_node,walk_node,way,edge_a,edge_b,cut):
        self.name=name;self.stop=NODE[stop];self.hinge=NODE[shore_node];self.walk=NODE[walk_node]
        self.wid=way;self.ids=[stop,shore_node,walk_node];self.v=unit(NODE[edge_b]-NODE[edge_a]);self.u=np.array([-self.v[1],self.v[0]])
        self.poly=np.array([NODE[i] for i in WAY[way][:-1]])
        self.cut=cut
        self.floatpoly=clip(self.poly,lambda p: np.dot(p-self.stop,self.u)-cut)
        self.dir=unit(self.walk-self.hinge)
        assert np.dot(self.dir,self.u)>.8
        # Choose roller nominal inside mapped floating plan, beyond the clipped inner edge.
        horizontal=(cut+1.15-np.dot(self.hinge-self.stop,self.u))/np.dot(self.dir,self.u)
        self.bridge_len=math.hypot(horizontal,DECK-PIVOT_Y)
        self.clearWidth=BRIDGE_WIDTH-2*WALK_MARGIN
    def state(self,tide):
        if abs(tide)>1.5+1e-9:raise ValueError('outside synthetic validation range')
        y=tide+DECK; dy=y-PIVOT_Y
        s=math.sqrt(self.bridge_len**2-dy**2)
        roller=self.hinge+self.dir*s
        a=xyz(self.hinge,PIVOT_Y);b=xyz(roller,y);c=xyz(self.stop,y)
        pre=xyz(self.stop-self.u*2.0,y)
        # Physical gate at CP744 inferred stern axis. Waterward boarding plate from stop;
        # boat transform sends CP744 local x=+13.4 at plate end and x=+12.5 just inside.
        # CP744 has the open stern perimeter at positive X, not negative X.
        face=self.stop+self.u*.85
        d=xyz(face,y)
        center=face+self.u*13.4
        e=xyz(center-self.u*12.5,y)
        f=xyz(center-self.u*9.5,y)
        return dict(tide=tide,waterY=tide,bridgePitchDeg=math.degrees(math.atan2(dy,s)),bridgeRollerXZ=roller.tolist(),
                    vesselOriginXYZ=xyz(center,tide).tolist(),vesselXDirectionXZ=(-self.u).tolist(),vesselZDirectionXZ=self.v.tolist(),
                    points=[a,b,pre,c,d,e,f],names=['shoreHinge','roller','pontoonGateApproach','mappedPontoonStop','plateVesselEdge','sternInterior','lowerDeckAisle'])
    def mesh(self,tide,out):
        s=self.state(tide); a,b,pre,c,d,e,f=s['points'];M=Mesh();y=tide+DECK
        M.slab(self.name+'_pontoon',self.floatpoly,y,1.0,'pontoon')
        M.slab(self.name+'_deck',self.floatpoly,y,.12,'deck')
        # perimeter rails broken at the boarding opening; likewise exclude bridge seam rail.
        for p,q in zip(self.floatpoly,np.roll(self.floatpoly,-1,axis=0)):
            if norm(q-p)<.1:continue
            v=q-p; length=norm(v); segs=[(0.,1.)]
            for gate,gap in [(self.stop, GATE_WIDTH),(xz(b),BRIDGE_WIDTH+1.0)]:
                h=np.clip(np.dot(gate-p,v)/np.dot(v,v),0,1)
                if norm(gate-(p+h*v))<2.0:
                    l=max(0,h-gap/(2*length));r=min(1,h+gap/(2*length))
                    segs=[part for lo,hi in segs for part in [(lo,min(hi,l)),(max(lo,r),hi)] if part[1]-part[0]>.003]
            for l,r in segs:M.rail(self.name+'_pontoon_rail',xyz(p+l*v,y),xyz(p+r*v,y))
        # Rigid sloping deck, handrails and chord/stringers, hinged shore end and sliding roller.
        M.beam(self.name+'_gangway_deck',a-np.array([0,.08,0]),b-np.array([0,.08,0]),BRIDGE_WIDTH,.16,'deck')
        perp=np.array([-self.dir[1],0,self.dir[0]])
        for side in [-1,1]:
            a0=a+side*perp*BRIDGE_WIDTH/2;b0=b+side*perp*BRIDGE_WIDTH/2
            M.rail(self.name+'_gangway_guard',a0,b0)
            M.beam(self.name+'_gangway_chord',a0-np.array([0,.35,0]),b0-np.array([0,.35,0]),.11,.23,'steel')
        # Flush transition plate, retracted until docked in runtime (OBJ is docked pose).
        M.beam(self.name+'_board_plate',c-np.array([0,.055,0]),d-np.array([0,.055,0]),GATE_WIDTH,.11,'steel')
        for side in [-1,1]:
            off=side*xyz(self.v*GATE_WIDTH/2,0);M.rail(self.name+'_plate_guard',c+off,d+off)
        # End fender geometry either side of stern alignment, no gate obstruction.
        for side in [-1,1]:
            p=self.stop+self.v*side*2.5
            M.beam(self.name+'_rubber_fender',xyz(p,y-.8),xyz(p,y-.05),.55,.55,'rubber')
        M.write(out)
        return M.material()
def build():
    # West pontoon separation from historical OSM combined footprint: u>=-7.25,
    # not a measured seam. East floating polygon is separately mapped (165246084).
    bs=[Berth('jinling','530696825','10289543491','8496653328','160033700','1720950795','7113796778',-7.25),
        Berth('dongchang','530695728','8836021741','8836021744','165246084','1768045866','8496653324',-9.30)]
    materials={'pontoon':(.14,.18,.21),'deck':(.36,.38,.39),'rail':(.53,.57,.60),'steel':(.26,.30,.34),'rubber':(.035,.035,.035)}
    with (P/'berth.mtl').open('w') as f:
        for key,c in materials.items(): f.write(f'newmtl {key}\nKd {c[0]} {c[1]} {c[2]}\nKs 0.18 0.18 0.18\nNs 45\n')
    result={}
    for B in bs:
        rr=[]
        for t in TIDES:
            s=B.state(float(t));a,b,pre,c,d,e,f=s['points']
            assert abs(norm(a-b)-B.bridge_len)<1e-8
            assert inside(xz(b),B.floatpoly)
            assert inside(xz(c),B.floatpoly)
            assert all(inside(xz(q+(r-q)*u),B.floatpoly)for q,r in [(b,pre),(pre,c)]for u in np.linspace(0,1,101))
            for q,r in [(b,pre),(pre,c)]:
                delta=xz(r-q);side=unit(np.array([-delta[1],delta[0]]))
                for u in np.linspace(0,.999,101):
                    for offset in [-.675,.675]:
                        assert inside(xz(q)+u*delta+side*offset,B.floatpoly), (B.name,t,u,offset)
            assert abs(c[1]-d[1])+abs(d[1]-e[1])+abs(e[1]-f[1])<1e-8
            # Exact shared endpoints support a local-component -> next-component transfer;
            # nudge tests sample both sides of seam, no warps as tide changes.
            assert norm(xz(c)-B.stop)<1e-8
            assert abs(np.dot(xz(d)-xz(c),B.u)-.85)<1e-8
            assert abs(np.dot(xz(e)-xz(d),B.u)-.9)<1e-8
            vx=np.asarray(s['vesselXDirectionXZ']);vz=np.asarray(s['vesselZDirectionXZ'])
            assert abs(np.linalg.det(np.column_stack([vx,vz]))-1)<1e-8
            origin=np.asarray(s['vesselOriginXYZ']);assert norm(d-origin-xyz(vx*13.4,DECK))<1e-8
            assert norm(f-origin-xyz(vx*9.5,DECK))<1e-8
            assert B.clearWidth>=1.35 and GATE_WIDTH>=1.35
            maxslope=abs((b[1]-a[1])/norm(xz(b)-xz(a)))
            rr.append({'tideM':float(t),'pitchDeg':s['bridgePitchDeg'],'slope':float(maxslope),'rollerMarginM':float(np.dot(xz(b)-B.stop,B.u)-B.cut)})
        poses={}
        for t in [-1.5,0,1.5]:
            fn=f'{B.name}-tide-{t:+.1f}.obj'
            counts=B.mesh(t,P/fn)
            s=B.state(t);s['points']=[v.tolist()for v in s['points']]
            poses[str(t)]={'obj':fn,'vertexFaceCounts':counts,**s}
        result[B.name]={'stopNode':B.ids[0],'hingeCandidateNode':B.ids[1],'walkReferenceNode':B.ids[2],'osmPlanWay':B.wid,'planSource':f'https://www.openstreetmap.org/way/{B.wid}',
            'stopAnchorXZ':B.stop.tolist(),'floatPlanXZ':B.floatpoly.tolist(),'pontoonCutAlongNormalM':B.cut,'rigidGangwayLengthCandidateM':B.bridge_len,
            'clearWidthCandidateM':B.clearWidth,'minimumTestedRollerMarginM':min(q['rollerMarginM']for q in rr),'maximumAbsolutePitchDeg':max(abs(q['pitchDeg'])for q in rr),
            'tideTests':rr,'examplePoses':poses}
    # State transitions: walking route components remain local to their carrier;
    # world pose = interpolation from the current tide state. Disconnect when sailing.
    states=['shore','gangway','pontoon','boardPlate','aboard','sailing','arrivalAboard','arrivalPlate','arrivalPontoon','arrivalGangway','arrivalShore']
    edges=list(zip(states,states[1:]))
    for before,after in edges:
        if before in ['pontoon','boardPlate','arrivalAboard','arrivalPlate']: assert before not in ['shore','gangway','sailing']
    report={'description':__doc__,'originWGS84':O,'verticalDatum':'synthetic Y=0 nominal water; fit to project/elevation data before integration',
        'sources':['https://www.jfdaily.com/staticsg/res/html/web/newsDetail.html?id=1194084','https://www.mot.gov.cn/xinwen/jiaotongyaowen/202601/t20260113_4197189.html','https://www.openstreetmap.org/relation/18785740','https://www.openstreetmap.org/node/530696825','https://www.openstreetmap.org/node/530695728'],
        'berths':result,'routeStates':states,'directedEdges':edges,'routeSemantics':'Store local segment progress and side offset, evaluate using current segment endpoints. Shore hinge fixed, floating pontoon and ferry rise together; gate closed and traversal disconnected on sailing. Incoming passengers exit before boarding; gate timing unknown. CP744 assumed aft gate, not actual verified dock procedure.',
        'limits':['All 2026 elevations, actual widths, pontoon cut, barge hull below deck, hinge location, roller overlap and boarding plate length are candidate approximations, not reconstructions from 2026 survey.','OSM footprints are mapped plan references and may predate 2026 replacement. East 165246081 approach area is mapped separately; near south Dongfu berth not included.','Tide sample range synthetic, not operational or accessibility certification. No exterior route over water outside pontoon/plate. No real sailing maneuvers or actual geometry collision validation of the CP744 vessel interiors.'],
        'testCount':len(bs)*len(TIDES),'routeCenterlineSupportSamples':len(bs)*len(TIDES)*202,'pontoonLateralClearanceSamples':len(bs)*len(TIDES)*404}
    (P/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':build()
