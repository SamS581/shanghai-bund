"""Illustrative passenger camera and rendered mesh motion, not an actual machine-control sequence."""
from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
def ease(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def lerp(a,b,w):return a+(b-a)*w
def mode(ride_s,mode):
 fps=30;board=5.4;close0=5.8;close1=7.4;arrival=close1+ride_s;open1=arrival+1.7;exit1=open1+5.2
 time=np.arange(0,(arrival+1.0 if mode=='118F-unregistered-exit' else exit1)+1/fps,fps**-1);door=np.zeros(len(time));pos=[];fwd=[];context=[];phase=[]
 for k,t in enumerate(time):
  if t<=board:
   a=ease(t/board);z=lerp(2.65,-1.35,a);rel=.028*np.sin(t*8.3)*np.sin(np.pi*a);y=1.65+.018*np.sin(t*11)*np.sin(np.pi*a);p=np.array([rel,y,z]);f=np.array([0,-.03,-1]);op=1;ph='board'
  elif t<close0:
   p=np.array([0,1.65,-1.35]);f=np.array([0,0,-1]);op=1;ph='settle'
  elif t<close1:
   p=np.array([0,1.65,-1.35]);a=ease((t-close0)/(close1-close0));f=np.array([np.sin(a*np.pi),.015,np.cos((1-a)*np.pi)]);op=1-a;ph='visual-door-close'
  elif t<arrival:
   a=(t-close1)/ride_s;look=.23+.34*np.sin(2*np.pi*a)**2;p=np.array([.009*np.sin(2*np.pi*t/5),1.65+.004*np.sin(2*np.pi*t/4),-1.35+.009*np.sin(2*np.pi*t/6)]);f=np.array([.18*np.sin(2*np.pi*a),np.sin(look),np.cos(look)]);op=0;ph='published-duration-cabin-ride'
  elif t<open1:
   p=np.array([0,1.65,-1.35]);a=ease((t-arrival)/(open1-arrival));f=np.array([0,.01+.15*(1-a),1]);op=a;ph='visual-door-open'
  else:
   a=ease((t-open1)/(exit1-open1));p=np.array([.02*np.sin(t*8)*np.sin(np.pi*a),1.65+.018*np.sin(t*11)*np.sin(np.pi*a),lerp(-1.35,2.65,a)]);f=np.array([0,-.02,1]);op=1;ph='disembark'
  if mode=='118F-unregistered-exit' and t>=arrival:
   # 118F public arrival officially documented, but exact interior topology not measured.
   # Stop demonstration at closed door frame rather than invent an exit route.
   p=np.array([0,1.65,-1.35]);f=np.array([0,.025,1]);op=0;ph='finish-no-registered-118f-interface'
  pos.append(p);fwd.append(f/np.linalg.norm(f));door[k]=op
  context.append(0 if t<close1+ride_s*.5 or mode=='118F-unregistered-exit' else 1)
  phase.append(ph)
 # purely graphic color/display frames, integral of time not altitude/speed instrumentation
 progress=np.clip((time-close1)/ride_s,0,1);screen=progress*15
 key=np.array([0,board,close0,close1,close1+ride_s*.5,arrival,open1,exit1])
 return {'t':time,'camera':np.asarray(pos),'forward':np.asarray(fwd),'doorOpenFraction':door,'visualMonitorProgress':progress,'screenFrameFloat':screen,'localHallContext':np.asarray(context),'phase':np.asarray(phase)},key
variants={}
for name,seconds in [('118F-unregistered-exit',55),('119F-historical-hall-example',54)]:
 a,key=mode(seconds,name)
 np.savez_compressed(P/(name+'-animation.npz'),**a)
 variants[name]={'publishedDurationContextSec':seconds,'totalClipSec':float(a['t'][-1]),'monitorFrameSet':'monitor-118f-visual' if seconds==55 else 'monitor-119f-visual','sampleRateHz':30,'clipKeyTimesSec':key.tolist(),'contextLegend':{'0':'B2 source-informed example','1':'119F historical observation-hall example'},'doorGeometryMotion':'left groups x -= 0.55*doorOpenFraction; right groups x += .55*doorOpenFraction. Door panels translate in visual local coordinates, no operational control system.',
 'cabinStaysAtSameLocalOrigin':True,'displayStatus':'Original abstract film and illustrative progress only; no actual machine readings, OEM control interface, accuracy or operating state.'}
(P/'ride-animation-public.json').write_text(json.dumps({'variants':variants,'limits':'Animations are view-only. 118F public destination verified but no exact exit module; 119F visual exemplar uses labeled historical hall source not claimed typical current route. Published durations approximate. No machinery or live controls.'},indent=2))
