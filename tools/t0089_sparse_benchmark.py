"""T0072 sparse expert dispatch correctness and fair decode benchmark."""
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
from splot.fast_decode import DeviceRunner,decode_d0
EXPECTED='3c80c8163b9666ca34620c62700617260f92865ed7a4fab18a9589a3a0969235'
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_tokens(t):return hashlib.sha256(json.dumps(list(t),separators=(',',':')).encode()).hexdigest()
def tree_close(a,b,atol=1e-4,rtol=1e-5):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.shape==b.shape and bool(torch.allclose(a,b,atol=atol,rtol=rtol))
 if isinstance(a,(tuple,list)):return isinstance(b,(tuple,list)) and len(a)==len(b) and all(tree_close(x,y,atol,rtol) for x,y in zip(a,b))
 if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(tree_close(a[k],b[k],atol,rtol) for k in a)
 if a is None or b is None:return a is b
 return a==b
def cache_close(a,b):
 if a is None or b is None:return a is b
 return (a.owner is b.owner and a.rows==b.rows and a.loops==b.loops and a.readouts==b.readouts and a.algorithm==b.algorithm and tree_close(a.states,b.states))
def timed(fn,device):
 torch.cuda.synchronize(device);t=time.perf_counter();v=fn();torch.cuda.synchronize(device);return v,time.perf_counter()-t
def route_equal(a,b):
 if len(a)!=len(b):return False
 for (ka,ra),(kb,rb) in zip(a,b):
  if ka!=kb or not torch.equal(ra.selected,rb.selected):return False
  if not torch.allclose(ra.probabilities,rb.probabilities,atol=1e-6,rtol=1e-6):return False
  if not torch.allclose(ra.weights,rb.weights,atol=1e-6,rtol=1e-6):return False
 return True
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--expected-checkpoint-sha256',required=True);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--config',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prompts',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--generate',type=int,default=32);p.add_argument('--repeats',type=int,default=3);p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':time.monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 if sha_file(a.checkpoint)!=a.expected_checkpoint_sha256:raise RuntimeError('A2 checkpoint hash mismatch')
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);config=mtp.load(a.config);panel=mtp.load(a.panel);prompts=mtp.load(a.prompts);state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('identity',{}).get('config_sha256')!=mtp.sha(config) or state.get('identity',{}).get('manifest_sha256')!=ds.manifest_sha256:raise RuntimeError('checkpoint identity mismatch')
 t50.configure_cuda();torch.manual_seed(config['training']['seed']);model,family,_=t50.build_model(config,a.device);model.load_state_dict(state['model']);model.eval()
 if family!='splot':raise RuntimeError('SPLOT required')
 target=DeviceRunner(model,loops=2,readouts=(2,))
 pdata=[]
 for row in prompts['old_prompts']+prompts['new_prompts']:
  if 'tokens' in row:toks=list(row['tokens'])[:512]
  else:
   b=ds.read_block(row['block_id']);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True);toks=[b['input_ids'][i] for i in runs[0][1]][:512]
  if hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest()!=row['token_sha256']:raise RuntimeError('prompt hash mismatch')
  pdata.append((row,toks))
 def set_fast(flag):
  model.enable_sparse_fast_decode() if flag else model.disable_sparse_fast_decode();model.reset_sparse_fast_decode_stats()
 def run_decode(prompt,max_new,fast,prefix=None):
  set_fast(fast);prefix=prefix if prefix is not None else target.advance(None,prompt);res=decode_d0(target,prompt,max_new,prefix=prefix);return res,model.sparse_fast_decode_stats()
 def run_forced(prompt,tokens,fast,prefix=None):
  set_fast(fast);state=prefix if prefix is not None else target.advance(None,prompt);outs=[]
  for tok in tokens:state=target.advance(state,[tok]);outs.append(state.next_logits.detach().clone())
  return outs,state,model.sparse_fast_decode_stats()
 stage('correctness')
 checks=[];failures=0
 for row,toks in pdata:
  for ctx,cont in ((128,32),(384,64)):
   prompt=toks[:ctx];natural=toks[ctx:ctx+cont]
   set_fast(False);prefix_ref=target.advance(None,prompt);ref=decode_d0(target,prompt,a.generate,prefix=prefix_ref);ref_stats=model.sparse_fast_decode_stats()
   fast,fast_stats=run_decode(prompt,a.generate,True,prefix=prefix_ref)
   tokens_ok=ref.tokens==fast.tokens
   logits_ok=tree_close(ref.prefix.next_logits,fast.prefix.next_logits)
   cache_ok=cache_close(ref.prefix.cache,fast.prefix.cache)
   # route equality on the first decode token, direct forward
   set_fast(False)
   with torch.no_grad():
    r_out=model(torch.tensor([[ref.tokens[0]]],device=a.device),torch.zeros(1,1,dtype=torch.long,device=a.device),torch.tensor([[prefix_ref.length]],device=a.device),torch.ones(1,1,dtype=torch.bool,device=a.device),loops=2,readouts=(2,),cache=prefix_ref.cache,use_cache=True)
   set_fast(True)
   with torch.no_grad():
    f_out=model(torch.tensor([[ref.tokens[0]]],device=a.device),torch.zeros(1,1,dtype=torch.long,device=a.device),torch.tensor([[prefix_ref.length]],device=a.device),torch.ones(1,1,dtype=torch.bool,device=a.device),loops=2,readouts=(2,),cache=prefix_ref.cache,use_cache=True)
   routes_ok=route_equal(r_out.routing,f_out.routing)
   # natural forced advancement
   ref_forced,ref_final,_=run_forced(prompt,natural,False,prefix=prefix_ref)
   fast_forced,fast_final,_=run_forced(prompt,natural,True,prefix=prefix_ref)
   forced_ok=all(tree_close(x,y) for x,y in zip(ref_forced,fast_forced)) and cache_close(ref_final.cache,fast_final.cache)
   ok=tokens_ok and logits_ok and cache_ok and routes_ok and forced_ok
   if not ok:failures+=1
   checks.append({'prompt_id':row['block_id'],'family_id':row['group_id'],'context':ctx,'continuation':cont,'tokens_ok':tokens_ok,'logits_ok':logits_ok,'cache_ok':cache_ok,'routes_ok':routes_ok,'forced_ok':forced_ok,'output_sha256':sha_tokens(ref.tokens),'fast_stats':fast_stats,'reference_stats':ref_stats})
 correctness={'schema':'splot-t0072-dispatch-correctness-v1','checkpoint_sha256':a.expected_checkpoint_sha256,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'checks':checks,'failures':failures,'passed':failures==0}
 write(out/'dispatch_correctness.json',correctness)
 if not correctness['passed']:
  if hb:hb.stop();stage('failed');raise SystemExit(1)
 stage('benchmark')
 torch.cuda.reset_peak_memory_stats(a.device);runs=[]
 for repeat in range(a.repeats):
  order=('reference','fast') if repeat%2==0 else ('fast','reference')
  for row,toks in pdata:
   for ctx,cont in ((128,32),(384,64)):
    prompt=toks[:ctx];natural=toks[ctx:ctx+cont]
    for system in order:
     fast=system=='fast';set_fast(fast);prefix,pref=timed(lambda:target.advance(None,prompt),a.device)
     decoded,dec=timed(lambda:decode_d0(target,prompt,a.generate,prefix=prefix),a.device)
     _,forced=timed(lambda:run_forced(prompt,natural,fast,prefix=prefix),a.device)
     runs.append({'repeat':repeat,'system':system,'prompt_id':row['block_id'],'family_id':row['group_id'],'context':ctx,'continuation':cont,'prefill_seconds':pref,'decode_seconds':dec,'total_seconds':pref+dec,'forced_seconds':forced,'tokens_sha256':sha_tokens(decoded.tokens),'fast_stats':model.sparse_fast_decode_stats()})
     stage('benchmark', repeat=repeat, prompt_id=row['block_id'], context=ctx, system=system)
 exact=defaultdict(dict)
 for r in runs:exact[(r['prompt_id'],r['context'],r['repeat'])][r['system']]=r['tokens_sha256']
 for key,v in exact.items():
  if v.get('reference')!=v.get('fast'):failures+=1
 def med(v):return statistics.median(v) if v else None
 pairs=[]
 for row,toks in pdata:
  for ctx in (128,384):
   ref=[r['decode_seconds'] for r in runs if r['system']=='reference' and r['prompt_id']==row['block_id'] and r['context']==ctx]
   fast=[r['decode_seconds'] for r in runs if r['system']=='fast' and r['prompt_id']==row['block_id'] and r['context']==ctx]
   if ref and fast:pairs.append({'prompt_id':row['block_id'],'family_id':row['group_id'],'context':ctx,'reduction':1-med(fast)/med(ref),'forced_reduction':1-med([r['forced_seconds'] for r in runs if r['system']=='fast' and r['prompt_id']==row['block_id'] and r['context']==ctx])/med([r['forced_seconds'] for r in runs if r['system']=='reference' and r['prompt_id']==row['block_id'] and r['context']==ctx])})
 families=defaultdict(list)
 for p in pairs:families[p['family_id']].append(p['reduction'])
 result={'schema':'splot-t0072-benchmark-v1','checkpoint_sha256':a.expected_checkpoint_sha256,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'runs':runs,'pairs':pairs,'paired_median_decode_reduction':med([p['reduction'] for p in pairs]),'paired_median_forced_reduction':med([p['forced_reduction'] for p in pairs]),'reduction_128':med([p['reduction'] for p in pairs if p['context']==128]),'reduction_384':med([p['reduction'] for p in pairs if p['context']==384]),'families':{k:med(v) for k,v in families.items()},'exact_failures':failures,'correctness_failures':failures,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(a.device),'test_blocks_read':False}
 result['target_10pct']=result['paired_median_decode_reduction'] is not None and result['paired_median_decode_reduction']>=.10
 result['passed']=correctness['passed'] and failures==0
 write(out/'benchmark.json',result)
 if hb:hb.stop();stage('done')
 print(json.dumps({k:result[k] for k in ('paired_median_decode_reduction','paired_median_forced_reduction','reduction_128','reduction_384','target_10pct','exact_failures','passed','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes')},indent=2))
 if not result['passed']:raise SystemExit(1)
if __name__=='__main__':main()
