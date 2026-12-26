"""Unit tests for deliberately isolated passenger-flow gates.
Not a real operator schedule or a certified boarding-control system."""
import itertools,json
from pathlib import Path
P=Path(__file__).resolve().parent
states=['raisedBund','observedSignalTowerUpperStair','unregisteredLowerStreet','localThreshold',
        'queue','fareGate','gangway','pontoon','boatConnector','aboard','sailing',
        'arrivalConnector','arrivalPontoon','exitGangway','exitThreshold']
def allowed(a,b,*,registered,docked,phase,fare,cleared):
    if (a,b)==('raisedBund','observedSignalTowerUpperStair'):return True
    if (a,b) in [('observedSignalTowerUpperStair','unregisteredLowerStreet'),('unregisteredLowerStreet','localThreshold')]:return registered
    if (a,b)==('localThreshold','queue'):return True
    if (a,b)==('queue','fareGate'):return fare
    if (a,b)==('fareGate','gangway'):return fare
    if (a,b)==('gangway','pontoon'):return fare
    if (a,b) in [('pontoon','boatConnector'),('boatConnector','aboard')]:return fare and docked and phase=='board' and cleared
    if (a,b)==('aboard','sailing'):return not docked and phase=='sail'
    if (a,b)==('sailing','arrivalConnector'):return docked and phase=='unload'
    if (a,b) in [('arrivalConnector','arrivalPontoon'),('arrivalPontoon','exitGangway'),('exitGangway','exitThreshold')]:return docked and phase=='unload'
    return False
count=0
for a,b in itertools.product(states,repeat=2):
 for r,d,phase,f,c in itertools.product([False,True],[False,True],['wait','board','sail','unload'],[False,True],[False,True]):
  result=allowed(a,b,registered=r,docked=d,phase=phase,fare=f,cleared=c);count+=1
  if result and (a,b) in [('pontoon','boatConnector'),('boatConnector','aboard')]:assert d and phase=='board' and f and c
  if result and (a,b) in [('sailing','arrivalConnector'),('arrivalConnector','arrivalPontoon')]:assert d and phase=='unload'
  if result and a=='queue':assert f
  if not r:assert not (result and (a,b) in [('observedSignalTowerUpperStair','unregisteredLowerStreet'),('unregisteredLowerStreet','localThreshold')])
  if a=='raisedBund':assert not (result and b in ['localThreshold','gangway','pontoon','boatConnector','aboard'])
  if a=='sailing' and not d:assert not result
# Positive full local sequence but deliberately excludes unverified upper approaches.
base=dict(registered=False,docked=True,phase='board',fare=True,cleared=True)
for a,b in zip(states[3:9],states[4:10]):assert allowed(a,b,**base)
summary={'combinationsTested':count,'localCandidateBoardingFlowPass':True,'unregisteredApproachBlocked':True,'sailingCannotReachPier':True,'noOutgoingBoardingBeforeIncomingClears':True,'note':'Logical interlocks; not verified runtime, operator timing or gate mechanism.'}
(P/'state-tests.json').write_text(json.dumps(summary,indent=2));print(summary)

if (P/'report.json').exists():
    r=json.loads((P/'report.json').read_text())
    r.setdefault('verificationAggregate',{})['logicalStateTestCount']=count
    (P/'report.json').write_text(json.dumps(r,indent=2))
