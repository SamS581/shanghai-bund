"""Approximate clear-day lighting from two authorized original source photos
and capture timestamp metadata. Public geographic location of the Bund (not
private EXIF GPS); NOAA approximate solar equations. One separate authorized
photo reserved for sky-color check. No real radiometry claim or source media
in public output. Keep capture timestamp private.
"""
import json,subprocess,datetime,math,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=Path('restore/daynight-review');train=('IMG_4253','IMG_4259');hold='IMG_4255'
def solar(dt,lat=31.24,lon=121.49,zone=8.):
 h=dt.hour+dt.minute/60+dt.second/3600;g=2*math.pi/365*(dt.timetuple().tm_yday-1+(h-12)/24);eq=229.18*(.000075+.001868*math.cos(g)-.032077*math.sin(g)-.014615*math.cos(2*g)-.040849*math.sin(2*g));dec=.006918-.399912*math.cos(g)+.070257*math.sin(g)-.006758*math.cos(2*g)+.000907*math.sin(2*g)-.002697*math.cos(3*g)+.00148*math.sin(3*g);ha=math.radians(((h*60+eq+4*lon-60*zone)%1440)/4-180);lat=math.radians(lat);el=math.asin(math.sin(lat)*math.sin(dec)+math.cos(lat)*math.cos(dec)*math.cos(ha));az=(math.degrees(math.atan2(math.sin(ha),math.cos(ha)*math.sin(lat)-math.tan(dec)*math.cos(lat)))+180)%360;return az,math.degrees(el)
angles=[]
for n in train:
 raw=S/(n+'-original-private.heic');s=subprocess.check_output(['identify','-format','%[EXIF:DateTimeOriginal] %[EXIF:OffsetTimeOriginal]',str(raw)],text=True).strip();assert s.endswith('+08:00');dt=datetime.datetime.strptime(s[:-7],'%Y:%m:%d %H:%M:%S');angles.append(solar(dt))
assert np.ptp(np.asarray(angles),axis=0).max()<2.
def color(n):
 im=np.asarray(Image.open(S/(n+'-1800-private.jpg')).convert('RGB')).astype(np.float32)/255.;h,w=im.shape[:2];y,x=np.indices((h,w));Y=y/h;X=x/w;blue=(im[:,:,2]-im[:,:,0]>.065)&(im[:,:,1]-im[:,:,0]>.025)&(im[:,:,2]-im[:,:,1]>.025)&(im.mean(-1)>.14)&(im.mean(-1)<.84);out=[]
 for lo,hi in ((.02,.16),(.18,.32),(.34,.55)):
  m=(Y>=lo)&(Y<hi)&(X>.03)&(X<.97)&blue;assert m.sum()>100;out.append(dict(encodedMedian=np.median(im[m],axis=0).tolist(),samples=int(m.sum())))
 return out
C=[color(n)for n in train];V=color(hold);enc=np.median([[q['encodedMedian']for q in row]for row in C],axis=0);src=np.asarray([q['encodedMedian']for q in V]);mae=np.abs(enc-src).mean(1);az,el=np.mean(angles,axis=0);a,e=np.deg2rad([az,el]);direction=[float(np.sin(a)*np.cos(e)),float(np.cos(a)*np.cos(e)),float(np.sin(e))];out=dict(sourceTrainingPhotos=2,reservePhotos=1,sunAzimuthDeg=float(az),sunElevationDeg=float(el),sunDirectionENU=direction,sourceSkyEncodedTopMidLow=enc.tolist(),reservedSkyBandMedianRGBError=mae.tolist(),trainingSkySamples=sum(q['samples']for row in C for q in row),sourceTimePrivate=True,limits='Capture-time solar direction derived from two authorized training photo timestamps, public Bund coordinates and NOAA approximate equations; separate reserved sky color comparison. Camera elevation mapping, atmospheric lighting, sun intensity, white balance and full-sphere sky are inferred. Do not claim calibrated HDRI or measured irradiance.');(R/'original-corridor-clear-day-lighting-prep-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('sunDirectionENU','sourceSkyEncodedTopMidLow')},flush=True)
