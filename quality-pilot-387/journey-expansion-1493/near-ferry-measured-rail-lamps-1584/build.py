"""Source-measured local rail and lamp candidate near Jinling public ferry.
No arbitrary shoreline extension; actual stone-pier extents unverified."""
from pathlib import Path
import json,math,sys,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'ferry-boarding-connection-prototype-1555'))
from build import Mesh,unit,norm,O
D=json.load(open(P/'rail-lamp-anchors-public.json'));Q={k:np.array(v['worldXYZ'])for k,v in D['anchors'].items()}
G=json.load(open(ROOT/'west-full-ground-direct-1570/direct-ground-1570-public.json'))
def ground(q):
    rows=G['rows'];xy=q[[0,2]]
    best=None
    for a,b in zip(rows,rows[1:]):
        p=np.array(a['centerXZ']);r=np.array(b['centerXZ']);v=r-p;t=np.clip((xy-p)@v/(v@v),0,1);d=norm(xy-(p+t*v))
        if best is None or d<best[0]:
            y=(1-t)*a['smoothedCandidateY']+t*b['smoothedCandidateY'];sta=(1-t)*a['stationM']+t*b['stationM'];best=(d,y,sta)
    return {'crossTrackDistanceM':float(best[0]),'centerlineProfileY':float(best[1]),'stationM':float(best[2]),'featureYMinusCenterlineProfileM':float(q[1]-best[1])}
def ring_loft(M,name,origin,axis,entries,mat,roundness=1.,n=28):
    axis=unit(axis);p=unit(np.cross(axis,[0,0,1])) if abs(axis[2])<.95 else unit(np.cross(axis,[1,0,0]));r=np.cross(axis,p)
    verts=[]
    for y,rad in entries:
        for th in np.linspace(0,2*np.pi,n,endpoint=False):
            a=np.sign(np.cos(th))*abs(np.cos(th))**roundness;b=np.sign(np.sin(th))*abs(np.sin(th))**roundness
            verts.append(origin+axis*y+rad*(a*p+b*r))
    f=[tuple(range(n-1,-1,-1))]
    for j in range(len(entries)-1):
        for i in range(n):
            ni=(i+1)%n;f.append((j*n+i,j*n+ni,(j+1)*n+ni,(j+1)*n+i))
    f.append(tuple((len(entries)-1)*n+i for i in range(n)))
    M.part(name,mat,verts,f)
def write(m,file):
    m.write(P/file);p=P/file;p.write_text(p.read_text().replace('mtllib berth.mtl','mtllib near-rail-lamps.mtl'))
def main():
    with open(P/'near-rail-lamps.mtl','w')as f:
        for n,c,ks,ns in [('pole',(.30,.33,.34),.55,60),('shade',(.80,.77,.62),.15,36),('cap',(.11,.13,.14),.4,42),('rail',(.035,.04,.045),.5,70),('wire',(.19,.21,.22),.55,85),('base_plate',(.34,.35,.35),.6,75)]:
            f.write(f'newmtl {n}\nKd {c[0]} {c[1]} {c[2]}\nKs {ks} {ks} {ks}\nNs {ns}\n')
    (P/'materials-public.json').write_text(json.dumps({'shade':{'baseColor':[.80,.77,.62],'roughness':.32,'transmissionCandidate':.48,'emissionMode':'runtime-specific; do not infer fixed lighting state or measured power'},'pole':{'roughness':.38,'metallic':.65},'rail':{'roughness':.33,'metallic':.75},'wire':{'roughness':.25,'metallic':.8},'limits':'Independently authored physical material candidates, no photographic textures or measured PBR response.'},indent=2))
    results={}
    for i in (1,2):
        base=Q[f'lamp{i}_shaft_foot'];top=Q[f'lamp{i}_shade_top'];axis=unit(top-base);L=norm(top-base)
        neck=Q['lamp1_shade_neck'] if i==1 else top-axis*norm(Q['lamp1_shade_top']-Q['lamp1_shade_neck'])
        U=unit(neck-base);poleH=norm(neck-base);shadeH=norm(top-neck);M=Mesh()
        # Slightly tapered square/round pole and mounting plate. Actual
        # section diameters/profile are visual estimates, not surveyed.
        ring_loft(M,'lamp_foot_plate',base,U,[(-.045,.135),(.012,.135)],'base_plate',.9)
        ring_loft(M,'lamp_pole',base,U,[(0.,.052),(.14,.05),(poleH*.38,.038),(poleH,.031)],'pole',1.)
        # Photograph shows broad upper cap, tapered enclosure, dark collar.
        # Lamp1 neck is separately measured; reuse its approximate vertical
        # profile only for Lamp2 (whose neck failed reserve).
        V=unit(top-neck)
        ring_loft(M,'lamp_shade',neck,V,[(0.,.045),(.09*shadeH,.10),(.32*shadeH,.17),(.85*shadeH,.22),(.99*shadeH,.22)],'shade',.63)
        ring_loft(M,'lamp_lower_collar',neck,V,[(-.02,.035),(.09*shadeH,.10)],'cap',.73)
        ring_loft(M,'lamp_top_cap',neck,V,[(.97*shadeH,.23),(shadeH,.23)],'cap',.73)
        assert norm(neck+V*shadeH-top)<1e-9 and norm(base+U*poleH-neck)<1e-9
        name=f'lamp{i}-source-axis-candidate.obj';write(M,name)
        results[f'lamp{i}']={'file':name,'vertices':len(M.v),'faces':len(M.f),'topXYZ':top.tolist(),'shaftFootXYZ':base.tolist(),'shaftFootToShadeTopSpanM':float(L),'shaftFootGroundComparison':ground(base),'shadeNeckXYZ':neck.tolist(),'shadeNeckSource':'separate point fit' if i==1 else 'inferred from lamp1 shade length, unselected independent neck fit','limits':'Axis anchors measured by source consistency; profiles, cover, footplate, emission inferred. Foot attaches to a stone top; no stone pier volume added because no independently validated full pier envelope.'}
    # Only the panel from the observed south side pier join to the one
    # measured post. No assumed continuation into neighboring posts.
    a=Q['south_pier_rail_join'];b=Q['rail_post_top'];bb=Q['rail_post_base'];M=Mesh()
    # approximate rod endpoint at pier follows measured post height and the
    # observed tilted guide; its lower position is not separately measured.
    ab=a-(b-bb)
    M.beam('measured_top_rail',a,b,.065,.052,'rail')
    M.beam('measured_post_lower',bb,bb+(b-bb)*.58,.065,.054,'rail')
    M.beam('measured_post_upper',bb+(b-bb)*.58,b,.065,.054,'rail')
    for t in np.linspace(.22,.84,6):
        M.beam('wire_infill',ab+(a-ab)*t,bb+(b-bb)*t,.012,.012,'wire')
    # Validate all centerline xz positions within source-supported interval.
    v=b-a;h=unit(v[[0,2]]);span=norm(v[[0,2]])
    assert 0<span<2
    for t in np.linspace(0,1,101):
        p=a+v*t;s=(p-a)[[0,2]]@h;assert -.000001<=s<=span+.000001
    write(M,'single-rail-panel-candidate.obj')
    results['rail']={'file':'single-rail-panel-candidate.obj','vertices':len(M.v),'faces':len(M.f),'pierRailJoinXYZ':a.tolist(),'postTopXYZ':b.tolist(),'postBaseXYZ':bb.tolist(),'postHeightM':float(b[1]-bb[1]),'postHorizontalLeanM':float(norm((b-bb)[[0,2]])),'supportedHorizontalRailSpanM':float(span),'postBaseGroundComparison':ground(bb),'spanCenterlineChecks':101,'unselectedPierFrontEdgeXYZ':Q['south_pier_visible_front_edge'].tolist(),'limits':'Only one supported rail interval. Secondary infill rods, section sizes and far rod junctions authored approximations. No stone volume or continuation beyond measured endpoints. Do not extrapolate east/west edge.'}
    report={'description':__doc__,'sourceAnchors':D,'geometry':results,'sourceGround':'west-full-ground-direct-1570/direct-ground-1570-public.json','groundComparisonLimits':'Ground is smoothed camera-centerline profile; cross-track offset substantial and lateral edge elevation may differ. Comparison only, not a reason to force-fit anchors to centerline.','coordinateFrame':O,'limits':'Geometry-only source-informed candidates. Fits use exploratory disjoint point reserves on training cameras, not untouched whole-panorama holdouts. No render/photorealism or complete railing claims. Exact pier volumes remain unobserved.'}
    (P/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
