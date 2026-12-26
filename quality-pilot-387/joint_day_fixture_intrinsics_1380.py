"""Joint shared-intrinsic near-field camera calibration for
eleven NEW public daytime training cameras. Prior 1351 bundle was dominated
by far geometry; actual near lamp projections expose translation errors.
Fit measured lamp axes/profile, prior orientation and far skyline controls,
reserve additional visible fixture geometry. No appearance reserve used."""
import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=d/'fixture-fit-1380';o.mkdir(exist_ok=True);Q=json.load(open(d/'prior-bundle-poses-1351-private.json'))['poses'];L={q['name']:q for q in json.load(open(p/'rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open(p/'lamp-pier-493-scene-report.json'))['supportSizes']};G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
P={'pearlTop':np.array([883.4889,466.,-251.6993]),'pearlSphere':np.array([883.4889,263.,-251.6993]),'magnolia':np.array([711.3,316.6,-1289.3])}
for k in range(42):
 key='lamp pole' if k==0 else f'lamp pole.{k:03d}'
 if key not in L or key not in H:continue
 a,b=np.asarray(L[key]['lo']),np.asarray(L[key]['hi']);x=(a[0]+b[0])/2;z=-(a[1]+b[1])/2;P[str(k)+'t']=np.array([x,b[2]+.39,z]);P[str(k)+'b']=np.array([x,a[2]+H[key],z])
# All points annotated on originals resized to 768x576 and cross-checked
# against predicted physical lamp IDs. Hide/occluded cap anchors omitted.
# First dictionary is fit controls; second independently withheld.
S={
 '00':({'7t':[652,240],'7b':[652,291],'8t':[556,255],'8b':[552,289],'magnolia':[600,213]},{'9t':[507,264],'9b':[506,289]}),
 '01':({'6t':[460,248],'6b':[461,305],'7t':[336,261],'7b':[336,305],'pearlTop':[529,142]},{'8t':[266,270],'9t':[224,278],'pearlSphere':[529,208]}),
 '03':({'7t':[102,254],'7b':[103,313],'6t':[280,249],'6b':[280,314],'pearlTop':[352,163]},{'22t':[518,249],'22b':[519,312],'21t':[750,235],'21b':[752,309],'pearlSphere':[352,222]}),
 '04':({'6t':[181,215],'6b':[182,295],'22t':[448,221],'22b':[450,291],'pearlTop':[277,130]},{'21t':[634,225],'21b':[635,292],'pearlSphere':[277,196]}),
 '05':({'6t':[70,211],'6b':[72,307],'22t':[384,229],'22b':[385,300],'pearlTop':[201,125]},{'21t':[545,236],'21b':[545,295],'20t':[655,243],'20b':[656,291],'pearlSphere':[201,196]}),
 '06':({'22t':[336,232],'21t':[495,242],'21b':[496,298],'pearlTop':[135,121]},{'20t':[589,250],'20b':[590,292],'pearlSphere':[135,198]}),
 '08':({'6t':[154,227],'6b':[151,337],'22t':[526,213],'pearlTop':[319,171]},{'22b':[530,321],'pearlSphere':[319,230]}),
 '09':({'6t':[218,224],'6b':[220,329],'22t':[614,184],'pearlTop':[371,166]},{'22b':[628,315],'pearlSphere':[372,225]}),
 '10':({'6t':[312,215],'6b':[315,320],'7t':[146,253],'7b':[148,312],'pearlTop':[456,152]},{'8t':[79,272],'pearlSphere':[461,211]}),
 '11':({'6t':[403,208],'6b':[401,323],'7t':[259,253],'7b':[259,317],'pearlTop':[564,141]},{'8t':[202,272],'9t':[176,281],'pearlSphere':[567,210]}),
 '13':({'7t':[532,249],'7b':[533,316],'8t':[478,278],'magnolia':[636,235]},{'9t':[458,290]})}

# Solve one focal multiplier and two radial corrections for the common
# device group, with independent camera extrinsics. Near fixture reserve
# labels are not used in optimization, nor are appearance reserve photos.
keys=list(S);N=len(keys);names=['wp/new-'+k+'.jpg' for k in keys];qs=[Q[n] for n in names];C0=np.array([q['C'] for q in qs]);R0=np.array([q['R'] for q in qs]);K0=np.array([q['Knormalized'] for q in qs])*[768,576,768,576];D0=np.array([q['radial'] for q in qs]);assert np.max(abs(K0-K0[0]))<1e-8 and np.max(abs(D0-D0[0]))<1e-8
A=[np.array([P[k] for k in S[key][0]]) for key in keys];U=[np.asarray(list(S[key][0].values())) for key in keys];B=[np.array([P[k] for k in S[key][1]]) for key in keys];V=[np.asarray(list(S[key][1].values())) for key in keys]
def decode(a):
 X=a[:6*N].reshape(N,6);C=C0+X[:,:3];R=Rotation.from_rotvec(X[:,3:]).as_matrix()@R0;K=K0.copy();K[:,:2]*=np.exp(a[-3]);D=D0+a[-2:];return C,R,K,D
def project(P,C,R,K,D):
 X=(P-C)@R.T;q=X[:,:2]/np.maximum(X[:,2,None],.01);r2=(q*q).sum(1);q*=1+D[0]*r2[:,None]+D[1]*r2[:,None]**2;return q*K[:2]+K[2:]
def cost(a):
 C,R,K,D=decode(a);X=a[:6*N].reshape(N,6);out=[]
 for k,key in enumerate(keys):
  pp=project(A[k],C[k],R[k],K[k],D[k]);sig=np.array([3. if j not in ('pearlTop','magnolia') else 4. for j in S[key][0]])
  out.extend(((pp-U[k])/sig[:,None]).ravel());out.extend(X[k,[0,2]]/2.2);out.append((C[k,1]-gy(C[k,0],C[k,2])-1.55)/.32);out.extend(X[k,3:]/np.deg2rad(1.5))
 # The shared lens was SfM-estimated. Permit moderate intrinsic refinement,
 # but regularize radial terms with the previous independent calibration.
 out.extend(a[-3:]/[.04,.035,.018])
 return np.array(out)
a0=np.zeros(6*N+3);lo=np.r_[np.tile([-7,-1.1,-7,-.095,-.095,-.095],N),[-.12,-.10,-.04]];hi=np.r_[np.tile([7,1.1,7,.095,.095,.095],N),[.12,.10,.04]]
fit=least_squares(cost,a0,bounds=(lo,hi),loss='soft_l1',f_scale=2.,max_nfev=200)
C,R,K,D=decode(fit.x);prior=json.load(open(d/'fixture-fit-1369/fixture-fit-1369-public.json'));previous={z['name']:z for z in prior['rows']};prevposes=json.load(open(d/'fixture-fit-1369/poses-1369-private.json'))['poses'];rows=[];poses=dict(prevposes);proof=Image.new('RGB',(3*512,4*415),'#222');dr=ImageDraw.Draw(proof)
for j,key in enumerate(keys):
 name=names[j];pp=project(A[j],C[j],R[j],K[j],D[j]);vv=project(B[j],C[j],R[j],K[j],D[j]);vv0=project(B[j],C0[j],R0[j],K0[j],D0[j]);ctrl=np.linalg.norm(pp-U[j],axis=1);r0=np.linalg.norm(vv0-V[j],axis=1);r1=np.linalg.norm(vv-V[j],axis=1);near=np.array([not k.startswith('pearl') for k in S[key][1]]);eye=C[j,1]-gy(C[j,0],C[j,2]);qual=bool(near.any() and np.median(r1[near])<min(7.,np.median(r0[near])*.80) and np.median(ctrl)<5 and 1.0<eye<2.15 and np.linalg.norm(C[j]-C0[j])<7 and (not (~near).any() or max(r1[~near])<11));pv=previous[name];# Same predeclared gate, select joint fit only if previous selected fit is not stronger.
 selected=bool(qual and (not pv['qualifiedCandidate'] or np.median(r1[near])<pv['nearReservedMedianAfter']))
 row={'name':name,'controlMedianPx768':float(np.median(ctrl)),'nearReservedMedianBefore':float(np.median(r0[near])),'nearReservedMedianAfter':float(np.median(r1[near])),'nearPriorFitMedian':pv['nearReservedMedianAfter'],'reservedTags':list(S[key][1]),'reservedAfterPx768':r1.tolist(),'eyeHeightM':float(eye),'cameraCorrectionM':float(np.linalg.norm(C[j]-C0[j])),'qualifiedCandidate':qual,'selectedOverPrior':selected};rows.append(row);print(row,flush=True)
 if selected:poses[name]=dict(qs[j],C=C[j].tolist(),R=R[j].tolist(),Knormalized=(K[j]/[768,576,768,576]).tolist(),radial=D[j].tolist(),fixtureCorrectionQualified=True,jointIntrinsicRefinement=True)
 im=Image.open(d/'images'/name).convert('RGB').resize((768,576));g=ImageDraw.Draw(im)
 for x,y in zip(U[j],pp):g.line([tuple(x),tuple(y)],fill='cyan',width=2);g.ellipse((x[0]-3,x[1]-3,x[0]+3,x[1]+3),outline='white')
 for x,y,z in zip(V[j],vv0,vv):g.line([tuple(x),tuple(y)],fill='orange',width=2);g.line([tuple(x),tuple(z)],fill='lime',width=2);g.ellipse((x[0]-3,x[1]-3,x[0]+3,x[1]+3),outline='yellow')
 im.thumbnail((512,384));xx=j%3*512;yy=j//3*415;proof.paste(im,(xx,yy));dr.text((xx+3,yy+388),f'{name} median {row["nearReservedMedianBefore"]:.1f} to {row["nearReservedMedianAfter"]:.1f}px | {selected}',fill='white')
proof.save(o/'joint-fixture-fit-1380-private.jpg',quality=92);rep={'rows':rows,'sharedNormalizedFocal':(K[0,:2]/[768,576]).tolist(),'sharedRadial':D[0].tolist(),'selectedJointCameras':sum(q['selectedOverPrior'] for q in rows),'additionalQualifiedCameras':sum(q['selectedOverPrior'] and not previous[q['name']]['qualifiedCandidate'] for q in rows),'limits':'Shared lens joint camera fit against training fixture and skyline geometry; independent tagged fixture reserve, unchanged 1369 admission thresholds. No held-out appearance color used. Source geometry approximate.'};(o/'joint-fixture-fit-1380-public.json').write_text(json.dumps(rep,indent=2));(o/'poses-1380-private.json').write_text(json.dumps({'poses':poses,'limits':rep['limits']},indent=2));print(rep,flush=True)
