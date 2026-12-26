"""Re-evaluate the south-facing source intrinsics after 1357 failed.
The 1357 provider focal is inconsistent with two known distant crown
bearings. Jointly fit shared focal and three TRAIN camera poses using the
same physical landmark controls. Reserve finance roof parapets and Bund
Center crown tip-span, excluded from optimization. No reserve photo used."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348';o=d/'south-registration-1358';o.mkdir(exist_ok=True)
# Reuse definitions only, not 1357 fitting side effects.
src=(p/'register_new_south_day_lamps_1357.py').read_text();exec(src[:src.index('for first,second in')].replace("o=d/'south-registration-1357'","o=d/'south-registration-1358'"))
# Refine source finance crown bulb and parapet edges from actual native crops.
uv[0][3]=[325.3,199.2];uv[1][3]=[339.6,194.7];uv[3][3]=[369.3,200.8]
reserveEdges={0:[[312.3,219.3],[334.8,221.2]],1:[[328.4,216.8],[349.9,219.1]],3:[[358.4,223.5],[380.1,225.4]]}
tip={0:[619,670],1:[641,698],3:[697,767]};P1,B1=lamp(22);P2,B2=lamp(21);pts=np.array([P1,B1,P2,F,B]);res=np.array([fin['frontLeftWorldM'],fin['frontRightWorldM']])
ang=np.linspace(0,2*np.pi,180,endpoint=False);c=np.asarray(bund['centerXZ']);rr=bund['outerRadiusM'];tips=np.c_[c[0]+rr*np.cos(ang),np.full(len(ang),bund['outerTipHeightM']),c[1]+rr*np.sin(ang)]
initial=[];prior=[];boundsL=[];boundsH=[]
for q in S:
 i=q['sourceIndex'];xz=c0+(np.asarray(q['metadata']['computed_geometry']['coordinates'])-origin)*[95100.,-111100.];prior.append(xz);initial.extend([xz[0]+1.5,ground(*xz)+1.5,xz[1],180,-3,0]);boundsL.extend([xz[0]-8,ground(*xz)+.75,xz[1]-8,150,-15,-8]);boundsH.extend([xz[0]+8,ground(*xz)+2.4,xz[1]+8,205,14,8])
def intr(f,q):
 k1,k2=q['metadata']['camera_parameters'][1:];return [f*768,f*768,384,288,k1,k2]
initial=np.r_[initial,.405];boundsL=np.r_[boundsL,.32];boundsH=np.r_[boundsH,.57]
def residual(x):
 f=x[-1];z=[]
 for j,q in enumerate(S):
  a=x[j*6:j*6+6];i=q['sourceIndex'];K=intr(f,q);P,dep=project(pts,a,K);target=np.array(uv[i]);z.extend(((P-target)/np.array([2,2,3,2.5,4])[:,None]).ravel());z.extend(np.maximum(0,.5-dep)*30);z.extend((a[[0,2]]-prior[j])/2.5);z.extend([(a[1]-ground(a[0],a[2])-1.5)/.30,a[5]/4])
 # The provider prior is weak: original images and real bearings dominate.
 z.append((f-.5104816)/.10);return np.asarray(z)
fit=least_squares(residual,initial,bounds=(boundsL,boundsH),loss='soft_l1',f_scale=2.,max_nfev=250);x=fit.x;f=x[-1];proof=Image.new('RGB',(3*768,610),'#222');dr=ImageDraw.Draw(proof);rows=[];poses={}
for j,q in enumerate(S):
 i=q['sourceIndex'];a=x[j*6:j*6+6];K=intr(f,q);P,dep=project(pts,a,K);R0,_=project(res,a,K);bnd,_=project(tips,a,K);predSpan=[float(bnd[:,0].min()),float(bnd[:,0].max())];te=[abs(predSpan[0]-tip[i][0])]
 if i!=3:te.append(abs(predSpan[1]-tip[i][1]))
 tgt=np.array(uv[i]);rv=np.linalg.norm(R0-reserveEdges[i],axis=1);ctrl=np.linalg.norm(P-tgt,axis=1);eye=a[1]-ground(a[0],a[2]);delta=np.linalg.norm(a[[0,2]]-prior[j]);qual=bool(np.median(ctrl)<4 and max(ctrl)<10 and np.median(rv)<8 and np.median(te)<12 and 1<eye<2.1 and delta<5 and (dep>0).all())
 im=Image.open(d/q['file']).convert('RGB').resize((768,576));g=ImageDraw.Draw(im)
 for u,v in zip(tgt,P):g.line([tuple(u),tuple(v)],fill='cyan',width=2);g.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white')
 for u,v in zip(reserveEdges[i],R0):g.line([tuple(u),tuple(v)],fill='orange',width=2);g.ellipse((u[0]-2,u[1]-2,u[0]+2,u[1]+2),outline='yellow')
 y=uv[i][4][1]+12;g.line((predSpan[0],y,predSpan[1],y),fill='yellow',width=2)
 proof.paste(im,(j*768,0));dr.text((j*768+5,580),f"TRAIN {i}: control median {np.median(ctrl):.1f}px | roof reserve {np.median(rv):.1f}px",fill='white')
 row={'sourceIndex':i,'medianControlPx768':float(np.median(ctrl)),'maxControlPx768':float(max(ctrl)),'independentFinanceParapetPx768':rv.tolist(),'independentCrownTipBoundsPx768':te,'independentCrownTipMedianPx768':float(np.median(te)),'eyeHeightM':float(eye),'geopriorDeltaM':float(delta),'qualifiedCandidate':qual};rows.append(row);poses[str(i)]={'id':q['id'],'file':q['file'],'C':a[:3].tolist(),'R':R(a[3:]).tolist(),'Knormalized':[f,f*768/576,.5,.5],'radial':K[4:],'qualifiedCandidate':qual};print(row,flush=True)
proof.thumbnail((1536,610));proof.save(o/'south-registration-1358-private.jpg',quality=94);rep={'providerFocalNormalized':.51048159395342,'sharedFittedFocalNormalized':float(f),'rows':rows,'qualifiedTrainingCameras':sum(x['qualifiedCandidate'] for x in rows),'limits':'TRAIN-only shared-intrinsic fit to independent measured physical landmarks. Approximate source crown control and crown bounds reserve, no direct surveyed camera or independent appearance validation yet.'};(o/'registration-1358-public.json').write_text(json.dumps(rep,indent=2));(o/'poses-1358-private.json').write_text(json.dumps(poses,indent=2));print(rep,flush=True)
