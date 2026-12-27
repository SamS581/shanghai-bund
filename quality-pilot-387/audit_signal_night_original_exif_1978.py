"""Original photo EXIF camera focal and GPS consistency audit. Output only
aggregate residuals and focal differences; do not expose exact owner GPS."""
import json,numpy as np,subprocess
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-east-multiview-1958';E=O/'mode-original-night-private';D=J/'signal-native-night-1695';rows=json.load(open(D/'night-source-camera-private.json'))['rows']
names=['owner-night-'+x for x in ['00','02','04','05','06','01','03']]
def parse(s):
 a=[float(a.split('/')[0])/float(a.split('/')[1]) for a in s.split(',')];return a[0]+a[1]/60+a[2]/3600
geo=[];mapc=[];focals=[]
for k in names:
 x=subprocess.check_output(['magick','identify','-format','%[EXIF:GPSLatitude]|%[EXIF:GPSLongitude]|%[EXIF:FocalLengthIn35mmFilm]',str(E/f'{k}-original-private.HEIC')],text=True).split('|');lat,lon=map(parse,x[:2]);q=next(a for a in rows if a['name']==k);c=q['centerBlender'];geo.append([lat,lon]);mapc.append([c[0],-c[1]])
 eq=q['fx']*np.hypot(36,24)/np.hypot(q['W'],q['H']);focals.append({'source':k,'original35mmEquivalent':float(x[2]),'scene35mmEquivalent':float(eq),'absoluteDifferenceMm':abs(float(x[2])-eq)})
geo=np.array(geo);mapc=np.array(mapc);origin=geo[0];d=(geo-origin)*[111195,111195*np.cos(np.deg2rad(origin[0]))];d=d[:,[1,0]];d[:,1]*=-1
# Physical ENU translation only; avoid fit by distorted scale or rotation.
p=d+np.median(mapc[:5]-d[:5],axis=0);err=np.linalg.norm(p-mapc,axis=1)
report={'limits':'Seven exact original owner images matched earlier mode source images; source camera focal from actual original metadata; physical ENU translation fit to five predeclared source training camera positions, two separate position checks. No exact original owner lat/lon or metadata file IDs published. Phone GPS uncertainty not a survey.','trainingPositionMedianM':float(np.median(err[:5])),'reservedPositionErrorM':err[5:].tolist(),'focalDifferences':focals}
(O/'east-night-original-exif-camera-audit-public.json').write_text(json.dumps(report,indent=2));print(report)
