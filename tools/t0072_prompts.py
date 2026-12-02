"""Freeze T0072 old 16 + eight new independent natural-continuation prompts."""
from __future__ import annotations
import argparse,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import corpus_bridge_v4 as bridge,t0052_pretraining as t52
from splot.dense import segments
NEW={'pl':[24060,23661,23428,24229],'en':[22662,24428,24698,22237]}
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(t):return hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest()
def info(ds,bid):
 b=ds.read_block(bid);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True)
 if not runs or runs[0][0]<512:raise RuntimeError(f'block {bid} lacks 512-token run')
 toks=[b['input_ids'][i] for i in runs[0][1]][:512];g=b['group_id']
 return {'block_id':bid,'domain':b['domain'],'language':b['language'],'group_id':g,'family_id':g.split('|')[0],'source_id':g.split('|')[-1],'run_length':runs[0][0],'token_sha256':sha(toks)}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--old-inference',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);old=load(a.old_inference)
 oldrows=[]
 for row in old['old_prompts']+old['new_prompts']:
  v=info(ds,row['block_id'])
  if v['token_sha256']!=row['token_sha256']:raise RuntimeError('old hash mismatch')
  v['origin']='T0068 frozen';oldrows.append(v)
 oldgroups={r['group_id'] for r in oldrows};oldids={r['block_id'] for r in oldrows};new=[]
 for lang,ids in NEW.items():
  for bid in ids:
   v=info(ds,bid);v['origin']='T0072 independent group'
   if bid in oldids or v['group_id'] in oldgroups or v['group_id'] in {r['group_id'] for r in new}:raise RuntimeError('new prompt not independent')
   if v['language']!=lang:raise RuntimeError('new prompt language mismatch')
   new.append(v)
 if len(new)!=8:raise RuntimeError('new prompt count')
 value={'schema':'splot-t0072-prompts-v1','frozen_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),'selection_rule':'old T0068 16 frozen; eight new blocks chosen before measurement by distinct group metadata, four PL and four EN, one 512-token run each; natural continuation is the next 32/64 tokens of the same document','contexts':[128,384],'continuation_tokens':{'128':32,'384':64},'old_prompts':oldrows,'new_prompts':new,'old_groups':sorted(oldgroups),'new_groups':sorted({r['group_id'] for r in new}),'no_reselection_after_measurement':True,'test_blocks_read':False}
 write(a.out,value);print(json.dumps({'old':len(oldrows),'new':len(new),'old_groups':len(oldgroups),'new_groups':len(value['new_groups']),'prompts':[(r['block_id'],r['language'],r['domain'],r['group_id']) for r in oldrows+new]},indent=2))
if __name__=='__main__':main()
