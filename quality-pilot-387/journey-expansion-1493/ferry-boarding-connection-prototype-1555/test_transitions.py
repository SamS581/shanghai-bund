"""State-machine smoke tests for local-coordinate walking continuity; not a runtime engine."""
import json
from pathlib import Path
import numpy as np
from build import Berth, xyz, DECK
P=Path(__file__).resolve().parent
west=Berth('jinling','530696825','10289543491','8496653328','160033700','1720950795','7113796778',-7.25)
east=Berth('dongchang','530695728','8836021741','8836021744','165246084','1768045866','8496653324',-9.30)
class Passenger:
    def __init__(self):self.berth=west;self.phase='board';self.seg=0;self.progress=0.;self.moored=True;self.incomingCleared=False;self.plateOpen=False;self.local=np.array([9.5,DECK,0.])
    def points(self,t):
        p=self.berth.state(t)['points']
        return p if self.phase=='board' else p[::-1]
    def position(self,t):
        if self.phase=='sail':raise ValueError('use ferry world transform while sailing')
        p=self.points(t);return p[self.seg]*(1-self.progress)+p[self.seg+1]*self.progress
    def step(self):
        if self.phase=='sail':return False
        if self.seg==5:return False
        target=self.seg+1
        crossing=(self.phase=='board' and target==3) or (self.phase=='exit' and target==2)
        if crossing and not (self.moored and self.plateOpen and (self.phase=='exit' or self.incomingCleared)):return False
        self.seg=target;self.progress=0;return True
    def depart(self):
        if self.phase!='board' or self.seg!=5 or self.progress!=1 or not self.moored:return False
        self.phase='sail';self.moored=False;self.plateOpen=False;return True
    def arrive(self):
        if self.phase!='sail':return False
        self.berth=east;self.phase='exit';self.seg=0;self.progress=0;self.moored=True;self.plateOpen=True;return True
    def ship_position(self,t):
        s=self.berth.state(t)
        return np.asarray(s['vesselOriginXYZ'])+xyz(np.asarray(s['vesselXDirectionXZ'])*self.local[0]+np.asarray(s['vesselZDirectionXZ'])*self.local[2],self.local[1])

blocked=0;seams=0;poses=0
for tide in np.linspace(-1.5,1.5,31):
    q=Passenger()
    assert not q.depart();blocked+=1
    for k in range(2):q.progress=1;old=q.position(tide);assert q.step();assert np.linalg.norm(old-q.position(tide))<1e-10;seams+=1
    q.progress=1;assert not q.step();blocked+=1
    q.plateOpen=True;assert not q.step();blocked+=1 # disembark before boarding
    q.incomingCleared=True
    for k in range(3):
        q.progress=1;old=q.position(tide);assert q.step();assert np.linalg.norm(old-q.position(tide))<1e-10;seams+=1
    q.progress=1;assert np.linalg.norm(q.position(tide)-q.ship_position(tide))<1e-9;poses+=1
    assert q.depart();assert not q.plateOpen and not q.moored;assert not q.step();blocked+=1
    assert q.arrive();assert np.linalg.norm(q.ship_position(-tide)-q.position(-tide))<1e-9;poses+=1
    for k in range(5):
        q.progress=1;old=q.position(-tide);assert q.step();assert np.linalg.norm(old-q.position(-tide))<1e-10;seams+=1
    q.progress=1;assert np.linalg.norm(q.position(-tide)-xyz(east.hinge,2.))<1e-10;poses+=1
report={'tideCases':31,'exactLocalTransitionSeams':seams,'blockedInvalidTransitions':blocked,'carrierTransformAndFixedShorePoseChecks':poses,'limits':'Route state and component-coordinate continuity only; no timing, crowd simulation or complete vessel collision model.'}
(P/'transition-tests.json').write_text(json.dumps(report,indent=2))
print(report)
