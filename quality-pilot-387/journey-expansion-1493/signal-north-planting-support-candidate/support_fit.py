import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;J=D.parent
R=json.load(open(J/'signal-north-planting-border-candidate/north-planting-border-public.json'));O=np.array(R['originXZ']);d=np.array(R['directionXZ']);n=np.array(R['normalXZ']);Y=R['grassY']
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
def unit(a):return a/np.linalg.norm(a)
def basis(c):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def project(i,q):
 f,r,u=basis(C[i]);p=np.asarray(q)-C[i];return np.stack([374.5+430*p@r/(p@f),274.5-430*p@u/(p@f)],-1)
def ray(i,p):
 f,r,u=basis(C[i]);x,y=p;return unit(f+(x-374.5)/430*r+(274.5-y)/430*u)
def xyz(q):
 s,o,y=q;v=O+s*d+o*n;return np.r_[v[0],y,v[1]]
def coord(q):return [(q[[0,2]]-O)@d,(q[[0,2]]-O)@n,q[1]]
def tri(ob):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in ob.items():
  r=ray(i,p);M=np.eye(3)-np.outer(r,r);A+=M;b+=M@C[i]
 return np.linalg.solve(A,b)
# Exact same front end face previously visible through crowds. Approximate picks; crop resolution as above.
obs={
 'leftTop':{65:[475,417],68:[460.5,394.5],69:[455,388.5]},
 'leftDarkBottom':{65:[477.5,435.2],68:[461.4,407.8],69:[456,400.5]},
 'leftStoneBottom':{65:[477.5,444.5],68:[461.5,414],69:[456.5,406.5]},
 'rightTopVisibleAgainstStair':{65:[509,417.4],68:[487,394.5],69:[478,388.5]},
 'rightDarkBottomVisibleAgainstStair':{65:[508,435.5],68:[486,407.5],69:[477.5,400.5]},
}
for k,o in obs.items():
 p=tri({i:v for i,v in o.items() if i!=69});print(k,np.round(p,3),np.round(coord(p),3),'res',np.linalg.norm(project(69,p)-o[69]),'train',[(i,np.linalg.norm(project(i,p)-o[i]))for i in [65,68]])
# Test fitted grass at south end vs nearby upper stair landing point / end sign.
print('grass ext',R['stationRangeM'],R['lawnCornersXYZ'])
# Seat facing camera is at near/south transverse limit, where exposed pale face is visible under seated visitors.
# Only mark exposed edges; cannot assert continuous longitudinal face.
seatTop={58:[[390,529],[405,532],[426,536]],62:[[515,450],[531,450],[547,450],[558,450]],65:[[519,421],[531,420.5],[543,422]],68:[[496,397],[509,398]]}
seatBottom={58:[[392,539],[407,542],[427,546]],62:[[516,456],[532,456],[545,456]],65:[[518,426],[531,426],[543,427]],68:[[497,402],[509,403]]}
# Fit each line with station, elevation, fixed transverse orientation. Robust, leave camera68 out.
def lineerr(p,data):
 a,b=[xyz([p[0],k,p[1]])for k in [-10,5]];errs=[]
 for i,v in data.items():
  u,w=project(i,[a,b]);e=unit(w-u);errs.extend((np.asarray(v)-u)@np.array([-e[1],e[0]]))
 return np.array(errs)
for label,dat in [('seatTop',seatTop),('seatBottom',seatBottom)]:
 r=least_squares(lambda p:lineerr(p,{i:v for i,v in dat.items() if i!=68}),[8,-2.7],loss='soft_l1',f_scale=2)
 print(label,r.x,'train',np.round(lineerr(r.x,{i:v for i,v in dat.items() if i!=68}),1),'reserve',lineerr(r.x,{68:dat[68]}))
 for i,pts in dat.items():
  print(i,[np.round(coord(C[i]+ray(i,p)*(r.x[1]-C[i][1])/ray(i,p)[1]),2)for p in pts])
# Near-facing visual fascia only, exact audited foot from existing mapped upper walkway.
# Use source-projected top lawn elevation, and existing-path ground tie only (not field-measured curb).
rows=json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-private.json'))['lawnRows']
ol=R['promenadeGrassEdgeOffset'];a=sorted([x for x in rows if abs(x['edgeOffset']-(ol+.08))<1e-4],key=lambda x:x['station'])
V=[];F=[];MM=[]
spans=[]
for u,v in zip(a[:-1],a[1:]):
 if any(k['near']['name']!='1656 upper path scoped to fitted landward edge' for k in [u,v]):continue
 s0=u['station'];s1=v['station'];y0=u['near']['xyz'][1]-.03;y1=v['near']['xyz'][1]-.03
 # closed thin facing, front at exact audited offset and back 12cm under grass; no 4m backing.
 o0=ol+.08;o1=o0+.12
 w=[xyz([s0,o0,Y]),xyz([s1,o0,Y]),xyz([s1,o1,Y]),xyz([s0,o1,Y]),xyz([s0,o0,y0]),xyz([s1,o0,y1]),xyz([s1,o1,y1]),xyz([s0,o1,y0])]
 f=np.array([(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
 V.extend(w);F.extend(f+len(V)-8);MM.extend([0]*12);spans.append([s0,s1,y0,y1])
V=np.asarray(V,np.float32);F=np.array(F,np.int32);MM=np.array(MM,np.int16)
np.savez_compressed(D/'north-lawn-near-path-fascia-inferred-unselected.npz',V=V,F=F,M=MM,UV=V[F][:,:,[0,2]]/2)
# nearby pale gray surfaces: bounded hand-drawn rectangles in static visible adjacent seating/planter end, not exact facade
from PIL import Image
rects={58:[[397,533,403,538],[417,540,423,544]],65:[[480,438,495,443],[500,439,506,444]],68:[[466,409,475,412]]}
colors={}
for i,rr in rects.items():
 im=np.asarray(Image.open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private'/f'capture-{i}-private.jpg').convert('RGB'));samples=[]
 for x0,y0,x1,y1 in rr:
  ar=im[y0:y1+1,x0:x1+1].reshape(-1,3)
  rrng=ar.max(1).astype(float)-ar.min(1)
  ar=ar[(rrng<35)&(ar.mean(1)>45)&(ar.mean(1)<210)]
  samples.extend(ar.tolist())
 colors[str(i)]={'sampleCount':len(samples),'medianSRGB':np.median(samples,axis=0).tolist() if samples else None}
def res(k,p):
 return {str(i):float(np.linalg.norm(project(i,p)-xy))for i,xy in obs[k].items()}
pts={k:tri({i:v for i,v in o.items() if i!=69})for k,o in obs.items()}
report={'description':'Optional narrow visual facing of raised lawn toward existing upper path only. NOT source triangulated and NOT full terrace support. Exact fitted grass geometry unchanged. 4m lower-bank support deliberately omitted. No claim of navigation or stone material identity.','spanM':sum(x[1]-x[0]for x in spans),'closedDisjointSections':len(spans),'omission':'Old retaining/guard intersects near offset at station -5.16; skip the two neighboring intervals rather than overwrite geometry, as well as 0.12m endpoint margins. Existing path hit at adjacent exact inset is a modeled geometry reference, not measured real grade.','frontOffset':ol+.08,'thicknessM':.12,'topY':Y,'bottomRangeY':[float(V[:,1].min()),max(x[2]for x in spans)],'spanStationAndFeetM':spans,'triangles':len(F),'visibleFaceMaterial':{'name':'estimated gray masonry from nearby seating and planar face','rgb':[.22,.23,.22],'roughness':.85},'adjacentMaterialColorSamples':colors,'lowerPlanterFeatureSeparate':{k:{'xyz':p.tolist(),'localStationOffsetY':coord(p),'trainAndReservePixelResiduals':res(k,p)}for k,p in pts.items()},'lowerPlanterInterpretation':'Train65/68 only, whole69 reserve. The obvious dark signage stone planter face is spatially separate from lawn; top Y approximately -3.65, bottom around -6.2, offsets +1.95 to -1.51, versus lawn -6.12 to -2.60. Some lower corner correspondences depth ambiguous; no candidate made for that face. It does NOT establish where actual 4m retaining wall is.','transverseSeatInterpretation':'Visible front edging of seated people toward nearer south beyond lawn; rough training fit station 11.48–12.14m; topY -2.58 bottomY -3.06; reserve68 errors 4–5.6px. The 0.48m seat fascia cannot be translated to this lawn edge without assumption.','longitudinalEvidence':'Continuous toe hidden by seated visitors in training55/58/62/65/68. No reliable independent line fit. The nearby gray stone is color reference ONLY; no photo texture or signage reused.'}
(D/'north-lawn-inferred-support-public.json').write_text(json.dumps(report,indent=2));print('fascia',report['spanM'],len(F),colors)
