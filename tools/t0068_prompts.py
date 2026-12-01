"""Freeze the T0068 prompt set: T0066 old eight + eight independent groups."""
from __future__ import annotations
import argparse,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import corpus_bridge_v4 as bridge,t0052_pretraining as t52
from splot.dense import segments
NEW={
 'pl':[23878,23475,22134,23718],
 'en':[24978,23888,23742,22703],
}
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_tokens(t):return hashlib.sha256(json.dumps(t,separators=(',',':')).encode()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--old-inference',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);old=load(a.old_inference)['prompts']
 def info(bid):
  b=ds.read_block(bid);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True)
  if not runs or runs[0][0]<512:raise RuntimeError(f'prompt block {bid} lacks a 512-token run')
  toks=[b['input_ids'][i] for i in runs[0][1]][:512]
  group=b['group_id'];return {'block_id':bid,'domain':b['domain'],'language':b['language'],'group_id':group,'family_id':group.split('|')[0],'source_id':group.split('|')[-1],'run_length':runs[0][0],'token_sha256':sha_tokens(toks)}
 frozen=[]
 for row in old:
  value=info(row['block_id'])
  if value['token_sha256']!=row['token_sha256']:raise RuntimeError(f'old prompt hash mismatch {row["block_id"]}')
  value['origin']='T0066 frozen';frozen.append(value)
 old_groups={r['group_id'] for r in frozen};new=[]
 for lang,ids in NEW.items():
  for bid in ids:
   value=info(bid);value['origin']='T0068 independent group'
   if value['language']!=lang:raise RuntimeError('new prompt language mismatch')
   if value['group_id'] in old_groups or value['group_id'] in {r['group_id'] for r in new}:raise RuntimeError('new prompt group not independent')
   new.append(value)
 if len(new)!=8:raise RuntimeError('new prompt count mismatch')
 value={'schema':'splot-t0068-prompts-v1','frozen_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),'selection_rule':'T0066 old eight frozen; eight new blocks chosen before timing by distinct group/component metadata, four PL and four EN, one 512-token run each','contexts':[128,512],'generated_tokens':32,'repeats':3,'eos':None,'old_prompts':frozen,'new_prompts':new,'old_groups':sorted(old_groups),'new_groups':sorted({r['group_id'] for r in new}),'old_duplicate_group':'comp:a799265e3dfb873d|ppc appears twice in the historical old set','no_reselection_after_timing':True,'test_blocks_read':False}
 write(a.out,value);print(json.dumps({'old':len(frozen),'new':len(new),'old_groups':len(old_groups),'new_groups':len({r['group_id'] for r in new}),'prompts':[(r['block_id'],r['language'],r['domain'],r['group_id']) for r in frozen+new]},indent=2))
if __name__=='__main__':main()
