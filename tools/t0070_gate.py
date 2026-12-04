"""T0070 prospective transactional and matched-partition numerical gate."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import corpus_bridge_v4 as bridge
from splot.dense import segments
from splot.fast_decode import (DeviceRunner,DevicePrefix,decode_d0,
                               decode_d2_device,decode_d2_joint,greedy_token)
from splot.recurrent import RecurrentCache
from splot.speculative import ModelRunner,generate
from speculation_trace import run_d0

EXPECTED='3c80c8163b9666ca34620c62700617260f92865ed7a4fab18a9589a3a0969235'
ATOL,RTOL=1e-4,1e-5
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_tokens(t):return hashlib.sha256(json.dumps(list(t),separators=(',',':')).encode()).hexdigest()

def tensor_stats(a,b):
 if not isinstance(b,torch.Tensor) or a.shape!=b.shape:return False,None,None
 if not (torch.isfinite(a).all() and torch.isfinite(b).all()):return False,None,None
 diff=(a-b).abs();den=ATOL+RTOL*b.abs()
 return bool(torch.allclose(a,b,atol=ATOL,rtol=RTOL)),float(diff.max()),float((diff/den).max())
def tree_stats(a,b):
 if isinstance(a,torch.Tensor):return tensor_stats(a,b)
 if isinstance(a,(tuple,list)):
  if not isinstance(b,(tuple,list)) or len(a)!=len(b):return False,None,None
  vals=[tree_stats(x,y) for x,y in zip(a,b)]
  return all(v[0] for v in vals),max((v[1] for v in vals if v[1] is not None),default=0.0),max((v[2] for v in vals if v[2] is not None),default=0.0)
 if isinstance(a,dict):
  if not isinstance(b,dict) or set(a)!=set(b):return False,None,None
  vals=[tree_stats(a[k],b[k]) for k in a]
  return all(v[0] for v in vals),max((v[1] for v in vals if v[1] is not None),default=0.0),max((v[2] for v in vals if v[2] is not None),default=0.0)
 if a is None or b is None:return a is b,0.0,0.0
 return a==b,0.0,0.0

def key_stats(a,b):
 j=dict(a.states);f=dict(b.states)
 out={}
 for key in sorted(f,key=str):
  ok,mx,norm=tree_stats(j[key],f[key]);out[str(key)]={'pass':ok,'max_abs':mx,'max_norm':norm}
 return out

def target_prefix_from_joint(joint):
 c=joint.cache
 states=tuple((k,v) for k,v in c.states if k[0] in ('P','C') or (k[0]=='Q' and k[1]==2))
 cache=RecurrentCache(c.owner,c.rows,2,(2,),states,c.algorithm)
 return DevicePrefix(joint.length,cache,joint.next_logits,joint.logits,readouts=(2,),offset2_depth=None)

class Replay:
 def __init__(self,model,prompt,separate=False):
  self.joint=DeviceRunner(model,loops=2,readouts=(1,2),offset2_depths=(1,))
  self.target=DeviceRunner(model,loops=2,readouts=(2,))
  self.shallow=DeviceRunner(model,loops=1,readouts=(1,),offset2_depths=(1,))
  self.separate=separate;self.j=self.joint.advance(None,list(prompt));self.t=self.target.advance(None,list(prompt));self.s=self.shallow.advance(None,list(prompt))
  self.max_cache=self.max_logits=0.0;self.rounds=0
 def __call__(self,*,round,committed,state,shallow_state=None,failed=False,rejected_offsets=()):
  self.rounds+=1;self.j=self.joint.advance(self.j,committed);self.t=self.target.advance(self.t,committed);self.s=self.shallow.advance(self.s,committed)
  if self.separate:
   ok,mx,norm=tree_stats(state.cache.states,self.t.cache.states);assert ok,f'round {round} target cache';self.max_cache=max(self.max_cache,mx or 0)
   ok,mx,norm=tree_stats(shallow_state.cache.states,self.s.cache.states);assert ok,f'round {round} shallow cache';self.max_cache=max(self.max_cache,mx or 0)
   ok,mx,norm=tree_stats(state.next_logits,self.t.next_logits);assert ok,f'round {round} target logits';self.max_logits=max(self.max_logits,mx or 0)
   ok,mx,norm=tree_stats(shallow_state.next_logits1,self.s.next_logits1);assert ok,f'round {round} shallow NTP logits';self.max_logits=max(self.max_logits,mx or 0)
   ok,mx,norm=tree_stats(shallow_state.next_offset2,self.s.next_offset2);assert ok,f'round {round} shallow offset2 logits';self.max_logits=max(self.max_logits,mx or 0)
  else:
   ok,mx,norm=tree_stats(state.cache.states,self.j.cache.states);assert ok,f'round {round} joint cache';self.max_cache=max(self.max_cache,mx or 0)
   for a,b,name in ((state.next_logits,self.j.next_logits,'target'),(state.next_logits1,self.j.next_logits1,'r1'),(state.next_offset2,self.j.next_offset2,'off2')):
    ok,mx,norm=tree_stats(a,b);assert ok,f'round {round} {name} logits';self.max_logits=max(self.max_logits,mx or 0)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--config',required=True,type=Path);p.add_argument('--panel',required=True,type=Path);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prompts',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda');p.add_argument('--generate',type=int,default=32);p.add_argument('--stage',type=Path);p.add_argument('--liveness',type=Path)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise FileExistsError('output must be empty')
 hb=mtp.Heartbeat(a.liveness) if a.liveness else None
 if hb:hb.start()
 def stage(phase,**extra):
  if a.stage:
   v={'updated_monotonic':__import__('time').monotonic(),'phase':phase};v.update(extra);mtp.write_atomic(a.stage,v)
 stage('start')
 if sha_file(a.checkpoint)!=EXPECTED:raise RuntimeError('checkpoint hash mismatch')
 ds=bridge.V4Dataset.open(a.dataset_root,a.manifest_sha256);config=mtp.load(a.config);panel=mtp.load(a.panel);prompts=mtp.load(a.prompts)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 if state.get('mode')!='A2' or state.get('config_sha256')!=mtp.sha(config) or state.get('manifest_sha256')!=ds.manifest_sha256 or state.get('panel_sha256')!=mtp.sha(panel):raise RuntimeError('checkpoint identity mismatch')
 t50.configure_cuda();torch.manual_seed(config['training']['seed']);model,family,_=t50.build_model(config,a.device);model.load_state_dict(state['model']);model.eval()
 if family!='splot':raise RuntimeError('SPLOT required')
 target=DeviceRunner(model,loops=2,readouts=(2,));joint=DeviceRunner(model,loops=2,readouts=(1,2),offset2_depths=(1,));shallow=DeviceRunner(model,loops=1,readouts=(1,),offset2_depths=(1,))
 ref_target=ModelRunner(model,2);ref_shallow=ModelRunner(model,1,offset2=True)
 allp=prompts['old_prompts']+prompts['new_prompts'];pdata=[]
 for row in allp:
  b=ds.read_block(row['block_id']);inp,_=t52.collate([b],'cpu');plans,_=segments(inp[1],inp[2],inp[3],(None,));runs=sorted(((len(ix),ix) for ix,_ in plans[0]),reverse=True);toks=[b['input_ids'][i] for i in runs[0][1]][:512]
  if hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest()!=row['token_sha256']:raise RuntimeError('prompt hash mismatch')
  pdata.append((row,toks))
 controls=[];failures=0;historical=[];transaction_max=0.0;candidate_gate=True
 for row,toks in pdata:
  for ctx in (128,512):
   prompt=toks[:ctx]
   oj=Replay(model,prompt);j=decode_d2_joint(joint,prompt,a.generate,commit_observer=oj)
   os=Replay(model,prompt,separate=True);s=decode_d2_device(target,shallow,prompt,a.generate,commit_observer=os)
   d0=decode_d0(target,prompt,a.generate)
   ref0=run_d0(ref_target,prompt,a.generate,greedy=True)
   refd2=generate(ref_target,ref_shallow,prompt,a.generate,strategy='D2',draft_length=2,greedy=True,rng=torch.Generator().manual_seed(42))
   tokens_ok=(j.tokens==d0.tokens==s.tokens==ref0.tokens==refd2.tokens)
   ft=target.advance(None,prompt+list(d0.tokens));fs=shallow.advance(None,prompt+list(d0.tokens))
   jq2=key_stats(j.prefix.cache,ft.cache);jq1=key_stats(j.prefix.cache,fs.cache);st=key_stats(s.prefix.cache,ft.cache);ss=key_stats(s.shallow_prefix.cache,fs.cache);d0st=key_stats(d0.prefix.cache,ft.cache)
   # candidate cross-partition <= max(1, separate control) per key
   gate=True;details={}
   for key,rowj in jq2.items():
    control=max(1.0,st.get(key,{'max_norm':0.0})['max_norm']);details['q2|'+key]={'joint':rowj['max_norm'],'control':control,'pass':rowj['max_norm']<=control};gate=gate and rowj['max_norm']<=control
   for key,rowj in jq1.items():
    control=max(1.0,ss.get(key,{'max_norm':0.0})['max_norm']);details['q1|'+key]={'joint':rowj['max_norm'],'control':control,'pass':rowj['max_norm']<=control};gate=gate and rowj['max_norm']<=control
   one_shot_bad=[key for key,row in jq2.items() if not row['pass']]
   controls.append({'prompt_id':row['block_id'],'context':ctx,'tokens_equal':tokens_ok,'transaction_joint_cache_max':oj.max_cache,'transaction_joint_logit_max':oj.max_logits,'transaction_separate_cache_max':os.max_cache,'transaction_separate_logit_max':os.max_logits,'one_shot_joint_keys':jq2,'one_shot_joint_q1_keys':jq1,'one_shot_separate_keys':st,'one_shot_separate_shallow_keys':ss,'one_shot_d0_keys':d0st,'candidate_gate':gate,'candidate_details':details,'historical_one_shot_bad_keys':one_shot_bad})
   transaction_max=max(transaction_max,oj.max_cache,oj.max_logits,os.max_cache,os.max_logits)
   if one_shot_bad:historical.append({'prompt_id':row['block_id'],'context':ctx,'keys':one_shot_bad})
   if not tokens_ok or not gate or oj.max_cache>=ATOL or oj.max_logits>=ATOL or os.max_cache>=ATOL or os.max_logits>=ATOL:failures+=1;candidate_gate=False
   # continued 32 target-only from joint final state
   tp=target_prefix_from_joint(j.prefix);cont=decode_d0(target,prompt,a.generate,prefix=tp)
   fresh=target.advance(None,prompt+list(j.tokens));base=decode_d0(target,prompt,a.generate,prefix=fresh)
   cont_ok=cont.tokens==base.tokens;cont_stats=key_stats(cont.prefix.cache,target.advance(None,prompt+list(j.tokens)+list(cont.tokens)).cache)
   if not cont_ok:failures+=1;candidate_gate=False
   controls[-1]['continued_tokens_equal']=cont_ok;controls[-1]['continued_cache']=cont_stats
 # forced tests on first prompt
 row,toks=pdata[0];prompt=toks[:128];d0=decode_d0(target,prompt,4);wrong1=(d0.tokens[0]+1)%config['dense']['vocab_size'];wrong2=(d0.tokens[1]+1)%config['dense']['vocab_size']
 first=decode_d2_joint(joint,prompt,2,forced_drafts=[[wrong1,d0.tokens[1]]]);second=decode_d2_joint(joint,prompt,2,forced_drafts=[[d0.tokens[0],wrong2]])
 forced_ok=(first.tokens==d0.tokens[:2] and second.tokens==d0.tokens[:2] and first.rejected_offsets==(1,) and second.rejected_offsets==(2,))
 eos_d=decode_d0(target,prompt,3,eos=d0.tokens[0]);eos_j=decode_d2_joint(joint,prompt,3,eos=d0.tokens[0]);eos_ok=(eos_d.tokens==(d0.tokens[0],) and eos_j.tokens==(d0.tokens[0],) and eos_d.prefix.length==len(prompt)+1 and eos_j.prefix.length==len(prompt)+1)
 budget_ok=all(decode_d0(target,prompt,b).tokens==decode_d2_joint(joint,prompt,b).tokens for b in (0,1,2,3))
 # transaction prefix errors
 try:target.advance(j.prefix,[1]);sig_ok=False
 except ValueError:sig_ok=True
 result={'schema':'splot-t0070-partition-numerics-v1','checkpoint_sha256':EXPECTED,'config_sha256':mtp.sha(config),'manifest_sha256':ds.manifest_sha256,'panel_sha256':mtp.sha(panel),'prompt_file_sha256':sha_file(a.prompts),'tolerance':{'atol':ATOL,'rtol':RTOL},'controls':controls,'historical_one_shot_failures':historical,'transaction_max':transaction_max,'candidate_cross_partition_gate':candidate_gate,'forced':{'first_second':forced_ok,'eos':eos_ok,'budget_0_1_2_3':budget_ok,'wrong_prefix_rejected':sig_ok},'failures':failures,'passed':candidate_gate and failures==0 and forced_ok and eos_ok and budget_ok and sig_ok,'test_blocks_read':False}
 write(out/'partition_numerics.json',result)
 if hb:hb.stop()
 stage('done' if result['passed'] else 'failed')
 print(json.dumps({k:result[k] for k in ('historical_one_shot_failures','transaction_max','candidate_cross_partition_gate','forced','failures','passed')},indent=2)[:8000])
 if not result['passed']:raise SystemExit(1)
if __name__=='__main__':main()
