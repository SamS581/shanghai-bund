"""Audit full provider sequence IDs for new November survey geometry.
Keep predeclared 170 photo roles unchanged. No raw imagery acquired;
new omitted frames are candidates only, not promoted into training.
"""
import os,urllib.request,urllib.parse,json
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'sequence-continuity-1501';d.mkdir(exist_ok=True);tasks=json.load(open(p/'original-panoramas-1497/predeclared-roles-1497-private.json'));T=os.environ['MAPILLARY_READ_TOKEN'];rows=[]
def get(path,params):
 u='https://graph.mapillary.com/'+path+'?'+urllib.parse.urlencode(params);h={'Authorization':'OAuth '+T,'User-Agent':'Bund-reconstruction-research/1.0'}
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=40)as r:return json.load(r)
for seq in sorted({q['sequence']for q in tasks}):
 try:
  r=get('image_ids',{'sequence_id':seq});ids=[q['id']for q in r['data']];old={q['id']for q in tasks if q['sequence']==seq};new=[x for x in ids if x not in old]
  row={'sequence':seq,'providerFullSequenceCount':len(ids),'knownSelected':len(old),'omittedIDs':new,'knownIDsFound':len(old&set(ids)),'more':bool(r.get('paging',{}).get('next'))};print(seq,len(ids),len(new),row['knownIDsFound'],flush=True);rows.append(row)
 except Exception as e:rows.append({'sequence':seq,'error':type(e).__name__});print(seq,type(e).__name__,flush=True)
(d/'sequence-audit-1501-private.json').write_text(json.dumps(rows,indent=2));(d/'sequence-audit-1501-public.json').write_text(json.dumps([{k:v for k,v in q.items()if k!='omittedIDs'}|{'omittedCount':len(q.get('omittedIDs',[]))}for q in rows],indent=2))
