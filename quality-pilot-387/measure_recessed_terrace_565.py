"""Measure both opposing rail slopes and the inner barrier from native
training imagery of the same recessed river-side viewing terrace.
Lower landing floor is inferred, not measured under crowd occlusion."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');N={q['label'].split('-train')[0]:q for q in json.load(open(p/'stairs-profile-564/cases-private.json'))};S={q['label'].split('-train')[0]:q for q in json.load(open(p/'stairs-south-565/cases-private.json'))}
north={
'p1':{'-55.91':(692,779),'-58.63':(906,748),'-61.62':(1128,750),'-64.21':(1280,725)},
'p2':{'-55.91':(578,809),'-58.63':(797,785),'-61.62':(1018,785),'-64.21':(1180,761)},
'p3':{'-55.91':(493,846),'-58.63':(720,809),'-61.62':(941,812),'-64.21':(1095,788)},
'p4':{'-55.91':(416,874),'-58.63':(645,831),'-61.62':(863,839)}
}
south={
'p1':{'-95.04':(960,727),'-91.32':(698,723),'-88.26':(493,720),'-85.06':(275,722)},
'p2':{'-95.04':(1045,758),'-91.32':(790,756),'-88.26':(584,750),'-85.06':(375,751)},
'p3':{'-95.04':(1112,784),'-91.32':(860,783),'-88.26':(660,776),'-85.06':(448,777)},
'p4':{'-95.04':(1180,811),'-91.32':(930,814),'-88.26':(724,799),'-85.06':(519,801)}
}
def rays(q,xy):
 xy=np.atleast_2d(xy);return np.c_[(xy+.5-q['size']/2)/q['focalPx'],np.ones(len(xy))]@np.asarray(q['RworldToCamera'])
def tri(O,C):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,pt in O.items():
  q=C[k];r=rays(q,pt)[0];r/=np.linalg.norm(r);H=np.eye(3)-np.outer(r,r);A+=H;b+=H@q['C']
 P=np.linalg.solve(A,b);e=[]
 for k,pt in O.items():
  q=C[k];v=(P-q['C'])@np.asarray(q['RworldToCamera']).T;uv=q['focalPx']*v[:2]/v[2]+q['size']/2-.5;e.append(float(np.linalg.norm(uv-pt)))
 return P,e
profiles=[]
for label,obs,C in [('north',north,N),('south',south,S)]:
 pts=[];err=[]
 for O in obs.values():
  P,e=tri(O,C);pts.append(P);err+=e
 pts=np.array(pts);a,b=np.polyfit(pts[:,2],pts[:,1],1);x=float(np.median(pts[:,0]));res=pts[:,1]-(a*pts[:,2]+b);profiles.append({'label':label,'P':pts.tolist(),'meanRailX':x,'ySlope':float(a),'yIntercept':float(b),'fitVerticalRMSEM':float(np.sqrt(np.mean(res**2))),'medianReprojectionPx':float(np.median(err)),'maxReprojectionPx':float(max(err))})
# Confirm both slopes extend beyond the manually corresponding posts using
# individually traced cap rays intersecting the measured near-parallel x plane.
northTraces={'-55.91':[(110,976),(270,927),(416,874),(578,809),(692,779)],'-58.63':[(460,900),(645,831),(720,809),(797,785),(906,748)],'-61.62':[(679,892),(863,839),(941,812),(1018,785),(1128,750)],'-64.21':[(975,820),(1095,788),(1180,761),(1280,725)],'-68.51':[(1145,943),(1240,917),(1325,891),(1410,864),(1512,832)]}
southTraces={'-95.04':[(960,727),(1045,758),(1112,784),(1180,811),(1275,844),(1320,855)],'-91.32':[(698,723),(790,756),(860,783),(930,814),(1020,843)],'-88.26':[(493,720),(584,750),(660,776),(724,799),(850,835)],'-85.06':[(275,722),(375,751),(448,777),(519,801),(600,824)]}
for r,O,C in zip(profiles,[northTraces,southTraces],[N,S]):
 allP=[]
 for k,xy in O.items():
  q=C[k];rays0=rays(q,xy);c=np.array(q['C']);P=c+rays0*((r['meanRailX']-c[0])/rays0[:,0])[:,None];allP.append(P)
 P=np.concatenate(allP);res=P[:,1]-(r['ySlope']*P[:,2]+r['yIntercept']);keep=abs(res)<.25;r['tracedRailP']=P[keep].tolist();r['traceMedianDeviationM']=float(np.median(abs(res)));r['traceCount']=int(keep.sum());r['tracedSpanM']=float(np.ptp(P[keep,2]))
wall={'nearEdge':{'-55.91':[(355,1026),(650,1023)],'-58.63':[(720,940),(915,939)],'-61.62':[(1254,928),(1360,929)]},'farEdge':{'-55.91':[(384,985),(630,976)],'-58.63':[(825,901),(915,902)],'-61.62':[(1254,900),(1360,900)]}}
wallrows=[]
for label,O in wall.items():
 A=[];b=[]
 for k,xy in O.items():
  q=N[k];r=rays(q,xy);normal=np.cross(*r);normal/=np.linalg.norm(normal);A.append(normal[:2]);b.append(normal@q['C']-normal[2]*(-58.6))
 A=np.array(A);b=np.array(b);pos=np.linalg.lstsq(A,b,rcond=None)[0];err=A@pos-b;wallrows.append({'label':label,'x':float(pos[0]),'y':float(pos[1]),'planeRMSEM':float(np.sqrt(np.mean(err**2)))})
# The two trained stair profiles determine shape. Bottom level is explicitly
# inferred by continuing slopes to a common low terrace, not a navigation claim.
rep={'profiles':profiles,'innerBarrierAtZMinus58p6':wallrows,'inferredLowerRailY':-3.95,'inferredRailHeightM':.96,'limits':'Both opposite slopes and local inner barrier lines observed from original training cameras; low landing and cross-section beneath crowd remain inferred. Main walk envelope unchanged.'};(p/'terrace-565-measurements-private.json').write_text(json.dumps(rep,indent=2));pub={'profiles':[{k:v for k,v in r.items() if k not in ['P','meanRailX','yIntercept','tracedRailP']} for r in profiles],'barrierPlaneRMSEM':[q['planeRMSEM'] for q in wallrows],'limits':rep['limits']};(p/'terrace-565-measurements-public.json').write_text(json.dumps(pub,indent=2));print(pub)
