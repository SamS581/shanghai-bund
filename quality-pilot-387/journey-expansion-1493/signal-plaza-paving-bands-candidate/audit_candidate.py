from sweep_surface import *
from PIL import Image,ImageDraw
A=np.load(O/'continuous-plaza-geometry-v1-private.npz');p=json.load(open(O/'continuous-plaza-geometry-v1-public.json'))
# exact signed convex overlapping area check; sum each triangle plan area and check no triangle inside old hull.
def area(q):return abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2 if len(q)>=3 else 0
h=hst.copy()
if np.sum(h[:,0]*np.roll(h[:,1],-1)-h[:,1]*np.roll(h[:,0],-1))<0:h=h[::-1]
def clip(poly,a,d):
 if len(poly)==0:return poly
 res=[];pr=poly[-1];vp=d[0]*(pr[1]-a[1])-d[1]*(pr[0]-a[0])
 for cu in poly:
  vc=d[0]*(cu[1]-a[1])-d[1]*(cu[0]-a[0])
  if (vp>=-1e-8)!=(vc>=-1e-8):res.append(pr+(cu-pr)*vp/(vp-vc))
  if vc>=-1e-8:res.append(cu)
  pr,vp=cu,vc
 return np.array(res)
def intersect(poly,hull):
 for aa,bb in zip(hull,np.roll(hull,-1,axis=0)):
  poly=clip(poly,aa,bb-aa)
  if len(poly)<3:return 0
 return area(poly)
over=sum(intersect(tr.copy(),h)for tr in A['ST'][A['F']])
rectsum=0;hullRemoved=0;rectOverlap=0;rr=[]
for q in p['candidateRectanglesST']:
 s0,s1,t0,t1=q['bounds'];rpoly=np.array([[s0,t0],[s1,t0],[s1,t1],[s0,t1]]);rectsum+=area(rpoly);hullRemoved+=intersect(rpoly,h);rr.append(rpoly)
for i,r in enumerate(rr):
 for j in range(i):rectOverlap+=intersect(r,rr[j])
mesh=sum(area(tr)for tr in A['ST'][A['F']]);print('area',rectsum,hullRemoved,mesh,over,rectOverlap,rectsum-hullRemoved-mesh)
assert over<.001 and abs(rectsum-hullRemoved-mesh)<.01 and rectOverlap<.001
# Independent geometric reserve observations in visible regions only. Raw pose errors retained.
Q=np.array(json.load(open(O/'strip-fit-public.json'))['cornersNearFarLandwardRiverwardXYZ']);poses=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'))
test=[
 ('whole87-near',87,'b',{0:[379,513],1:[470,623]}),
 ('whole87-far',87,'p',{2:[541,387],3:[631,392]}),
 ('whole82-far',82,'p',{2:[547,396],3:[609,396]}),
 # reserve92 far landward only, river/near edge behind rail.
 ('whole92-far-landward',92,'p',{2:[548,386]}),
 ('refined71-far',71,'b',{2:[890,292],3:[945,294]}),
 ('refined72-far',72,'b',{2:[837,297],3:[895,302]})]
rows=[]
for name,i,k,obs in test:
 c=np.array(poses[i]['candidateCameraLocalM'])if name.startswith('whole')else C[i]
 pred=np.array([projection(c,Q[j],BT if k=='b' else PT,BF if k=='b'else PF)for j in obs]);truth=np.array(list(obs.values()));e=np.linalg.norm(pred-truth,axis=1)
 rows.append({'name':name,'cornerCount':len(obs),'medianRawPx':float(np.median(e)),'individualPx':e.tolist(),'predicted':pred.tolist(),'manualPick':truth.tolist()})
# Actual footprint visual map, no photo underneath, for integration safety.
lo=np.array([-5.,-11.]);hi=np.array([44.,8]);sc=24;sz=np.round((hi-lo)*sc).astype(int);im=Image.new('RGB',tuple(sz),(240,240,236));dr=ImageDraw.Draw(im)
def px(q):return tuple((np.array(q)-lo)*sc)
for pol,key in zip(rr,p['candidateRectanglesST']):
 dr.polygon([px(q)for q in pol],fill=[(80,87,88),(100,113,104),(200,199,192)][key['material']],outline='white')
dr.polygon([px(q)for q in h],fill=(190,150,80),outline='black');dr.text(px([1,-.9]),'preserved source-fit old hull',fill='black')
for a0 in p['planterClearanceDiagnostics']:
 x,y=px(a0['centerST']);dr.ellipse((x-7,y-7,x+7,y+7),fill=(180,24,43));dr.text((x+8,y),str(a0['module']),fill='black')
dr.text((5,5),'Signal lower plaza candidate ST: dark observed paving bands, pale connector/aprons, amber old hull, red existing planter centers',fill='black');im.save(O/'geometry-scope-public.png')
report={'rectanglesPlanAreaM2':rectsum,'existingMeasuredHullRemovedM2':hullRemoved,'exactNewMeshPlanAreaM2':mesh,'meshOldHullOverlapM2':over,'pairwiseCandidateRectangleOverlapM2':rectOverlap,'areaClosureDifferenceM2':rectsum-hullRemoved-mesh,'reserveCornerDiagnostics':rows,'limits':'Whole reserves unrefined, raw pose bias and manual picking ambiguity; only clearly visible corners, no independent terrain survey. No actual rendering or lower public access claim.'}
(O/'continuous-plaza-audit-public.json').write_text(json.dumps(report,indent=2,default=lambda x: float(x)));print(report)
