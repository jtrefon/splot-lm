"""T0070 frozen paired benchmark after the prospective gate passes."""
from __future__ import annotations
import argparse,hashlib,json,statistics,sys,time
from collections import defaultdict
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from splot.dense import segments
from splot.fast_decode import (DeviceRunner,decode_d0,decode_d2_device,decode_d2_joint)
EXPECTED='c380037bf9e9a5e19e5370553ca1002c828c993fc6e3d1c2a475fd3f42e35f83'
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_tokens(t):return hashlib.sha256(json.dumps(list(t),separators=(',',':')).encode()).hexdigest()
def timed(fn,device):
 torch.cuda.synchronize(device);a=time.perf_counter();v=fn();torch.cuda.synchronize(device);return v,time.perf_counter()-a
def prompt_tokens(row,ds,ctx,expected):
 if 'tokens' in row:toks=list(row['tokens'])[:512]
 else:
  b=ds.read_block(row['block_id']);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True);toks=[b['input_ids'][i] for i in runs[0][1]][:512]
 if hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest()!=expected:raise RuntimeError('prompt hash mismatch')
 return toks[:ctx]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-checkpoint-sha256',required=True);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--config',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prompts',required=True,type=Path);p.add_argument('--gate',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--generate',type=int,default=32);p.add_argument('--repeats',type=int,default=3);p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 gate=load(a.gate)
 if not gate.get('passed'):raise RuntimeError('prospective gate did not pass')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 if sha_file(a.checkpoint)!=a.expected_checkpoint_sha256:raise RuntimeError('checkpoint hash mismatch')
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);config=mtp.load(a.config);panel=mtp.load(a.panel);prompts=mtp.load(a.prompts);state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('identity',{}).get('config_sha256')!=mtp.sha(config) or state.get('identity',{}).get('manifest_sha256')!=ds.manifest_sha256:raise RuntimeError('checkpoint identity mismatch')
 t50.configure_cuda();torch.manual_seed(config['training']['seed']);model,family,_=t50.build_model(config,a.device);model.load_state_dict(state['model']);model.eval()
 target=DeviceRunner(model,loops=2,readouts=(2,));joint=DeviceRunner(model,loops=2,readouts=(1,2),offset2_depths=(1,));shallow=DeviceRunner(model,loops=1,readouts=(1,),offset2_depths=(1,))
 pdata=[]
 for row in prompts['old_prompts']+prompts['new_prompts']:
  pdata.append((row,prompt_tokens(row,ds,512,row['token_sha256'])))
 systems=('D0','D2-separate','D2-joint')
 # warmup and memory probes, not timed for the benchmark
 stage('warmup')
 for system in systems:
  prompt=pdata[0][1][:128]
  if system=='D0':decode_d0(target,prompt,a.generate)
  elif system=='D2-separate':decode_d2_device(target,shallow,prompt,a.generate)
  else:decode_d2_joint(joint,prompt,a.generate)
 torch.cuda.synchronize(a.device)
 memory={}
 for system in systems:
  torch.cuda.reset_peak_memory_stats(a.device);prompt=pdata[0][1][:128]
  if system=='D0':decode_d0(target,prompt,a.generate)
  elif system=='D2-separate':decode_d2_device(target,shallow,prompt,a.generate)
  else:decode_d2_joint(joint,prompt,a.generate)
  torch.cuda.synchronize(a.device);memory[system]={'peak_allocated':torch.cuda.max_memory_allocated(a.device),'peak_reserved':torch.cuda.max_memory_reserved(a.device)}
 torch.cuda.reset_peak_memory_stats(a.device)
 stage('benchmark')
 groups=[];runs=[];failures=0
 for repeat in range(a.repeats):
  order=systems if repeat%3==0 else (('D2-separate','D2-joint','D0') if repeat%3==1 else ('D2-joint','D0','D2-separate'))
  for row,toks in pdata:
   for ctx in (128,512):
    prompt=toks[:ctx];group={'repeat':repeat,'prompt_id':row['block_id'],'context':ctx,'family_id':row['group_id'],'origin':row.get('origin'),'systems':{}}
    for system in order:
     first={}
     def observer(**kw):
      if 't' not in first:first['t']=time.perf_counter()
     if system=='D0':
      prefix,pref=timed(lambda:target.advance(None,prompt),a.device);start=time.perf_counter();result,dec=timed(lambda:decode_d0(target,prompt,a.generate,prefix=prefix,commit_observer=observer),a.device)
     elif system=='D2-separate':
      pt,pf=timed(lambda:target.advance(None,prompt),a.device);ps,sf=timed(lambda:shallow.advance(None,prompt),a.device);pref=pf+sf;start=time.perf_counter();result,dec=timed(lambda:decode_d2_device(target,shallow,prompt,a.generate,prefix_target=pt,prefix_shallow=ps,commit_observer=observer),a.device)
     else:
      prefix,pref=timed(lambda:joint.advance(None,prompt),a.device);start=time.perf_counter();result,dec=timed(lambda:decode_d2_joint(joint,prompt,a.generate,prefix=prefix,commit_observer=observer),a.device)
     ttft=pref+(first['t']-start if 't' in first else dec)
     unexamined=result.proposed-result.accepted-result.rejected
     entry={'system':system,'prefill_seconds':pref,'decode_seconds':dec,'total_seconds':pref+dec,'ttft_seconds':ttft,'tokens':len(result.tokens),'tokens_sha256':sha_tokens(result.tokens),'target_calls':result.target_calls,'shallow_calls':result.shallow_calls,'proposed':result.proposed,'accepted':result.accepted,'rejected':result.rejected,'unexamined':unexamined,'correction':result.correction,'bonus':result.bonus,'rejected_offsets':list(result.rejected_offsets),'transfer_bytes':8*len(result.tokens),'logit_transfer_bytes':0}
     group['systems'][system]=entry;runs.append({'repeat':repeat,'prompt_id':row['block_id'],'context':ctx,'family_id':row['group_id'],**entry})
    d0sha=group['systems']['D0']['tokens_sha256'];group['exact_equal_d0']=all(v['tokens_sha256']==d0sha for v in group['systems'].values());
    if not group['exact_equal_d0']:failures+=1
    groups.append(group)
 def median(v):return statistics.median(v) if v else None
 agg={}
 for system in systems:
  for ctx in (128,512):
   rows=[r for r in runs if r['system']==system and r['context']==ctx]
   agg[f'{system}-{ctx}']={'runs':len(rows),'median_decode_seconds':median([r['decode_seconds'] for r in rows]),'median_total_seconds':median([r['total_seconds'] for r in rows]),'median_ttft_seconds':median([r['ttft_seconds'] for r in rows]),'target_calls':median([r['target_calls'] for r in rows]),'shallow_calls':median([r['shallow_calls'] for r in rows]),'accepted':sum(r['accepted'] for r in rows),'rejected':sum(r['rejected'] for r in rows),'proposed':sum(r['proposed'] for r in rows),'unexamined':sum(r['unexamined'] for r in rows),'bonus':sum(r['bonus'] for r in rows),'correction':sum(r['correction'] for r in rows),'transfer_bytes':sum(r['transfer_bytes'] for r in rows)}
 def paired(system):
  pairs=[];families=defaultdict(list)
  for row,toks in pdata:
   for ctx in (128,512):
    d0=[r['decode_seconds'] for r in runs if r['system']=='D0' and r['prompt_id']==row['block_id'] and r['context']==ctx]
    cand=[r['decode_seconds'] for r in runs if r['system']==system and r['prompt_id']==row['block_id'] and r['context']==ctx]
    if d0 and cand:
     red=1-median(cand)/median(d0);item={'prompt_id':row['block_id'],'context':ctx,'family_id':row['group_id'],'origin':row.get('origin'),'reduction':red};pairs.append(item);families[row['group_id']].append(red)
  return pairs,{k:median(v) for k,v in families.items()}
 comp={}
 for system in ('D2-separate','D2-joint'):
  pairs,families=paired(system);reds=[p['reduction'] for p in pairs]
  comp[system]={'pairs':pairs,'paired_median_reduction':median(reds),'reduction_128':median([p['reduction'] for p in pairs if p['context']==128]),'reduction_512':median([p['reduction'] for p in pairs if p['context']==512]),'reduction_old':median([p['reduction'] for p in pairs if p['origin']=='T0066 frozen']),'reduction_new':median([p['reduction'] for p in pairs if p['origin']=='T0068 independent group']),'families':families,'target_10pct':median(reds) is not None and median(reds)>=.10}
 result={'schema':'splot-t0070-benchmark-v1','checkpoint_sha256':a.expected_checkpoint_sha256,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'gate_sha256':sha_file(a.gate),'prompt_count':len(pdata),'contexts':[128,512],'generated_tokens':a.generate,'repeats':a.repeats,'eos':None,'groups':groups,'runs':runs,'aggregate':agg,'comparisons':comp,'memory_probe':memory,'correctness_failures':failures,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(a.device),'test_blocks_read':False}
 result['passed']=failures==0 and all(g['exact_equal_d0'] for g in groups)
 result['target_10pct']=comp['D2-joint']['target_10pct']
 write(out/'benchmark.json',result)
 if hb:hb.stop();stage('done')
 print(json.dumps({k:result[k] for k in ('aggregate','comparisons','memory_probe','correctness_failures','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','passed','target_10pct')},indent=2)[:14000])
 if not result['passed']:raise SystemExit(1)
if __name__=='__main__':main()
