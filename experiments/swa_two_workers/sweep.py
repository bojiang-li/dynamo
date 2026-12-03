"""Check each page boundary after evicting only the shared SWA prefix."""
from pathlib import Path
import json
import runpy
import sys

root=Path(__file__).resolve().parent
sys.argv=[str(root/'engine.py'),'rust','paged']
context=runpy.run_path(str(root/'engine.py'),run_name='__main__')
a=context['a']
b=context['b']
matched=context['matched']
path=context['a1']
rows=[]
for boundary in range(16,len(path)+1,16):
    fork=path[:boundary]+list(range(7000,7016))
    am=matched(a,fork)
    bm=matched(b,fork)
    rows.append({'boundary':boundary,'a':am,'b':bm})
assert [row['boundary'] for row in rows if row['a']['full']>row['b']['full'] and row['a']['usable']<row['b']['usable']]==[112,128,144]
assert [row['a']['usable'] for row in rows if row['boundary'] in (128,144,160,176)]==[0,0,160,176]
(root/'endpoint-sweep.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:print(row['boundary'],row['a']['full'],row['a']['usable'],row['b']['full'],row['b']['usable'])
