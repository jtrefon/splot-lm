"""T0068 device-resident greedy D0/D2 and joint R2 shared-prefix benchmark."""
from __future__ import annotations
import argparse,hashlib,json,statistics,sys,time
from collections import defaultdict
from pathlib import Path
import torch
TOOLS=Path(__file__).resolve().parent
sys.path.insert(0,str(TOOLS))
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from splot.dense import segments
from splot.fast_decode import (DeviceRunner,decode_d0,decode_d2_device,
                               decode_d2_joint,greedy_token)
from splot.speculative import ModelRunner,generate
from speculation_trace import run_d0

EXPECTED='3c80c8163b9666ca34620c62700617260f92865ed7a4fab18a9589a3a0969235'
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_tokens(t):return hashlib.sha256(json.dumps(list(t),separators=(',',':')).encode()).hexdigest()
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def tree_close(a,b,atol=1e-4,rtol=1e-5):
 if isinstance(a,torch.Tensor):
  if not isinstance(b,torch.Tensor) or a.shape!=b.shape:return False,None
  if not (torch.isfinite(a).all() and torch.isfinite(b).all()):return False,None
  d=float((a-b).abs().max());return bool(torch.allclose(a,b,atol=atol,rtol=rtol)),d
 if isinstance(a,(tuple,list)):
  if not isinstance(b,(tuple,list)) or len(a)!=len(b):return False,None
  vals=[tree_close(x,y,atol,rtol) for x,y in zip(a,b)]
  return all(v[0] for v in vals),max((v[1] for v in vals if v[1] is not None),default=0.0)
 if isinstance(a,dict):
  if not isinstance(b,dict) or set(a)!=set(b):return False,None
  vals=[tree_close(a[k],b[k],atol,rtol) for k in a]
  return all(v[0] for v in vals),max((v[1] for v in vals if v[1] is not None),default=0.0)
 if a is None or b is None:return a is b,0.0
 return a==b,0.0

def cache_subset(joint,fresh):
 j=dict(joint.states);f=dict(fresh.states)
 if not set(f)<=set(j):return False,None
 return tree_close({k:j[k] for k in f},f)

def cache_full(a,b):
 if a is None or b is None:return a is b,None
 if a.owner is not b.owner or a.rows!=b.rows or a.loops!=b.loops or a.readouts!=b.readouts or a.algorithm!=b.algorithm:return False,None
 return tree_close(a.states,b.states)

def prompt_tokens(ds,block_id,context,expected):
 b=ds.read_block(block_id)
 if b['split']!='validation':raise RuntimeError('prompt block is not validation')
 inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True)
 if not runs or runs[0][0]<512:raise RuntimeError('prompt block lacks 512 run')
 toks=[b['input_ids'][i] for i in runs[0][1]][:512]
 if hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest()!=expected:raise RuntimeError('prompt token hash mismatch')
 return toks[:context]

def timed(fn,device):
 torch.cuda.synchronize(device);t=time.perf_counter();v=fn();torch.cuda.synchronize(device);return v,time.perf_counter()-t

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--config',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prompts',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--generate',type=int,default=32);p.add_argument('--repeats',type=int,default=3);p.add_argument('--reference-prompts',type=int,default=4);p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 if sha_file(a.checkpoint)!=EXPECTED:raise RuntimeError('A2 checkpoint hash mismatch')
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);config=mtp.load(a.config);panel=mtp.load(a.panel);prompts=mtp.load(a.prompts)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('mode')!='A2' or state.get('step')!=384:raise RuntimeError('checkpoint mode/step mismatch')
 if state.get('config_sha256')!=mtp.sha(config) or state.get('manifest_sha256')!=ds.manifest_sha256 or state.get('panel_sha256')!=mtp.sha(panel):raise RuntimeError('checkpoint identity mismatch')
 if prompts.get('contexts')!=[128,512] or prompts.get('generated_tokens')!=a.generate:raise RuntimeError('prompt contract mismatch')
 t50.configure_cuda();torch.manual_seed(config['training']['seed'])
 model,family,_=t50.build_model(config,a.device);model.load_state_dict(state['model']);model.eval()
 if family!='splot':raise RuntimeError('SPLOT checkpoint required')
 target=DeviceRunner(model,loops=2,readouts=(2,),device=a.device)
 joint=DeviceRunner(model,loops=2,readouts=(1,2),offset2_depths=(1,),device=a.device)
 shallow=DeviceRunner(model,loops=1,readouts=(1,),offset2_depths=(1,),device=a.device)
 ref_target=ModelRunner(model,2);ref_shallow=ModelRunner(model,1,offset2=True)
 all_prompts=prompts['old_prompts']+prompts['new_prompts']
 prompt_data=[]
 for row in all_prompts:
  prompt_data.append((row,prompt_tokens(ds,row['block_id'],512,row['token_sha256'])))
 stage('correctness')
 # Correctness across all prompts/contexts, compare after all systems.
 correctness=[];failures=0;max_cache=0.0;max_logits=0.0
 for row,toks in prompt_data:
  for context in (128,512):
   prompt=toks[:context]
   d0=decode_d0(target,prompt,a.generate)
   rd0=run_d0(ref_target,prompt,a.generate,greedy=True)
   refd2=generate(ref_target,ref_shallow,prompt,a.generate,strategy='D2',draft_length=2,greedy=True,rng=torch.Generator().manual_seed(42))
   sep=decode_d2_device(target,shallow,prompt,a.generate)
   jt=decode_d2_joint(joint,prompt,a.generate)
   tokens_ok=(d0.tokens==rd0.tokens==refd2.tokens==sep.tokens==jt.tokens)
   # cache/logit checks
   f_target=target.advance(None,prompt+list(d0.tokens));f_shallow=shallow.advance(None,prompt+list(d0.tokens))
   d0_logits,dl=tree_close(d0.prefix.next_logits.detach().cpu().double(),rd0.target.next_logits);max_logits=max(max_logits,dl or 0.0)
   d0_cache,dc=cache_full(d0.prefix.cache,f_target.cache);max_cache=max(max_cache,dc or 0.0)
   jt_q2,jc2=cache_subset(jt.prefix.cache,f_target.cache);max_cache=max(max_cache,jc2 or 0.0)
   jt_q1,jc1=cache_subset(jt.prefix.cache,f_shallow.cache);max_cache=max(max_cache,jc1 or 0.0)
   jt_logits,jl=tree_close(jt.prefix.next_logits.detach().cpu().double(),rd0.target.next_logits);max_logits=max(max_logits,jl or 0.0)
   sep_logits,sl=tree_close(sep.prefix.next_logits.detach().cpu().double(),rd0.target.next_logits);max_logits=max(max_logits,sl or 0.0)
   ok=tokens_ok and d0_logits and d0_cache and jt_q2 and jt_q1 and jt_logits and sep_logits
   failures+=0 if ok else 1
   correctness.append({'prompt_id':row['block_id'],'context':context,'tokens_equal':tokens_ok,'d0_logits_close':d0_logits,'d0_cache_close':d0_cache,'joint_q2_close':jt_q2,'joint_q1_close':jt_q1,'joint_logits_close':jt_logits,'separate_logits_close':sep_logits,'output_sha256':sha_tokens(d0.tokens)})
 # forced rejection / EOS / budgets on first prompt
 row,toks=prompt_data[0];prompt=toks[:128]
 d0=decode_d0(target,prompt,4);st=joint.advance(None,prompt);q1=greedy_token(st.next_logits1);q2=greedy_token(st.next_offset2)
 wrong1=(q1+1)%config['dense']['vocab_size'];wrong2=(q2+1)%config['dense']['vocab_size']
 first=decode_d2_joint(joint,prompt,2,forced_drafts=[[wrong1,q2]]);second=decode_d2_joint(joint,prompt,2,forced_drafts=[[q1,wrong2]])
 f_target=target.advance(None,prompt+list(first.tokens));fc,_=cache_subset(first.prefix.cache,f_target.cache)
 forced_ok=(first.tokens==d0.tokens[:2] and second.tokens==d0.tokens[:2] and first.correction==1 and second.correction==1 and fc)
 eos=decode_d0(target,prompt,3,eos=d0.tokens[0]);eos_j=decode_d2_joint(joint,prompt,3,eos=d0.tokens[0])
 eos_ok=(eos.tokens==(d0.tokens[0],) and eos_j.tokens==(d0.tokens[0],))
 budget_ok=all(len(decode_d0(target,prompt,b).tokens)==len(decode_d2_joint(joint,prompt,b).tokens)==b for b in (1,2,3))
 try:target.advance(joint.advance(None,prompt), [1]);sig_ok=False
 except ValueError:sig_ok=True
 forced={'forced_first_second':forced_ok,'eos':eos_ok,'budget_1_2_3':budget_ok,'wrong_cache_signature_rejected':sig_ok,'first_tokens_equal_d0':first.tokens==d0.tokens[:2],'second_tokens_equal_d0':second.tokens==d0.tokens[:2],'eos_d0_length':len(eos.tokens),'eos_joint_length':len(eos_j.tokens)}
 greedy={'schema':'splot-t0068-greedy-correctness-v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'checks':correctness,'failures':failures,'max_cache_abs':max_cache,'max_logit_abs':max_logits,'tolerance':{'atol':1e-4,'rtol':1e-5},'forced':forced,'passed':failures==0 and forced_ok and eos_ok and budget_ok and sig_ok}
 write(out/'greedy_correctness.json',greedy)
 if not greedy['passed']:
  if hb:hb.stop();stage('failed');raise SystemExit(1)
 stage('benchmark')
 torch.cuda.reset_peak_memory_stats(a.device)
 groups=[];runs=[]
 systems=('D0','D2-separate','D2-joint')
 for repeat in range(a.repeats):
  order=systems if repeat%3==0 else (('D2-separate','D2-joint','D0') if repeat%3==1 else ('D2-joint','D0','D2-separate'))
  for row,toks in prompt_data:
   for context in (128,512):
    prompt=toks[:context];group={'repeat':repeat,'prompt_id':row['block_id'],'context':context,'systems':{}}
    for system in order:
     if system=='D0':
      prefix,pref=timed(lambda:target.advance(None,prompt),a.device);result,dec=timed(lambda:decode_d0(target,prompt,a.generate,prefix=prefix),a.device);_,tt=timed(lambda:decode_d0(target,prompt,1,prefix=prefix),a.device)
     elif system=='D2-separate':
      pt,pf=timed(lambda:target.advance(None,prompt),a.device);ps,sf=timed(lambda:shallow.advance(None,prompt),a.device);pref=pf+sf
      result,dec=timed(lambda:decode_d2_device(target,shallow,prompt,a.generate,prefix_target=pt,prefix_shallow=ps),a.device);_,tt=timed(lambda:decode_d2_device(target,shallow,prompt,1,prefix_target=pt,prefix_shallow=ps),a.device)
     else:
      prefix,pref=timed(lambda:joint.advance(None,prompt),a.device);result,dec=timed(lambda:decode_d2_joint(joint,prompt,a.generate,prefix=prefix),a.device);_,tt=timed(lambda:decode_d2_joint(joint,prompt,1,prefix=prefix),a.device)
     entry={'system':system,'prefill_seconds':pref,'decode_seconds':dec,'total_seconds':pref+dec,'ttft_seconds':pref+tt,'tokens':len(result.tokens),'tokens_sha256':sha_tokens(result.tokens),'target_calls':result.target_calls,'shallow_calls':result.shallow_calls,'proposed':result.proposed,'accepted':result.accepted,'rejected':result.rejected,'correction':result.correction,'bonus':result.bonus}
     group['systems'][system]=entry;runs.append({'repeat':repeat,'prompt_id':row['block_id'],'context':context,**entry})
    d0tokens=group['systems']['D0']['tokens_sha256'];group['exact_equal_d0']=all(v['tokens_sha256']==d0tokens for v in group['systems'].values())
    if not group['exact_equal_d0']:failures+=1
    # Full cache/logit checks are in greedy_correctness.json before timing.
    groups.append(group)
 # reference subset
 ref_subset=[]
 for row,toks in prompt_data[:a.reference_prompts]:
  for context in (128,512):
   prompt=toks[:context]
   rd0,td0=timed(lambda:run_d0(ref_target,prompt,a.generate,greedy=True),a.device)
   rd2,td2=timed(lambda:generate(ref_target,ref_shallow,prompt,a.generate,strategy='D2',draft_length=2,greedy=True,rng=torch.Generator().manual_seed(42)),a.device)
   ref_subset.append({'prompt_id':row['block_id'],'context':context,'d0_decode_seconds':td0,'d2_decode_seconds':td2,'d0_sha256':sha_tokens(rd0.tokens),'d2_sha256':sha_tokens(rd2.tokens),'equal':rd0.tokens==rd2.tokens})
 # aggregates and paired ratios
 def median(values):return statistics.median(values) if values else None
 agg={}
 for system in systems:
  for context in (128,512):
   rows=[r for r in runs if r['system']==system and r['context']==context]
   agg[f'{system}-{context}']={'runs':len(rows),'median_decode_seconds':median([r['decode_seconds'] for r in rows]),'median_total_seconds':median([r['total_seconds'] for r in rows]),'median_ttft_seconds':median([r['ttft_seconds'] for r in rows]),'target_calls':median([r['target_calls'] for r in rows]),'shallow_calls':median([r['shallow_calls'] for r in rows]),'accepted':sum(r['accepted'] for r in rows),'rejected':sum(r['rejected'] for r in rows),'proposed':sum(r['proposed'] for r in rows),'bonus':sum(r['bonus'] for r in rows)}
 comp={}
 for system in ('D2-separate','D2-joint'):
  pairs=[];byctx={128:[],512:[]}
  for row,toks in prompt_data:
   for context in (128,512):
    d0=[r['decode_seconds'] for r in runs if r['system']=='D0' and r['prompt_id']==row['block_id'] and r['context']==context]
    cand=[r['decode_seconds'] for r in runs if r['system']==system and r['prompt_id']==row['block_id'] and r['context']==context]
    if d0 and cand:
     ratio=median(cand)/median(d0);pairs.append({'prompt_id':row['block_id'],'context':context,'reduction':1-ratio});byctx[context].append(1-ratio)
  comp[system]={'pairs':pairs,'paired_median_reduction':median([p['reduction'] for p in pairs]),'reduction_128':median(byctx[128]),'reduction_512':median(byctx[512]),'target_10pct':median([p['reduction'] for p in pairs]) is not None and median([p['reduction'] for p in pairs])>=.10}
 free,total=torch.cuda.mem_get_info(a.device)
 result={'schema':'splot-t0068-benchmark-v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'prompt_count':len(prompt_data),'old_prompts':len(prompts['old_prompts']),'new_prompts':len(prompts['new_prompts']),'contexts':[128,512],'generated_tokens':a.generate,'repeats':a.repeats,'eos':None,'groups':groups,'runs':runs,'aggregate':agg,'comparisons':comp,'reference_subset':ref_subset,'correctness_failures':failures,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(a.device),'gpu_free_end_bytes':free,'gpu_total_bytes':total,'test_blocks_read':False}
 result['passed']=failures==0 and all(g['exact_equal_d0'] for g in groups) and greedy['passed']
 result['target_10pct']=comp['D2-joint']['target_10pct']
 write(out/'benchmark.json',result)
 if hb:hb.stop()
 stage('done')
 print(json.dumps({k:result[k] for k in ('aggregate','comparisons','reference_subset','correctness_failures','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','passed','target_10pct')},indent=2)[:14000])
 if not result['passed']:raise SystemExit(1)
if __name__=='__main__':main()
