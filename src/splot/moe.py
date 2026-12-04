"""Deterministic all-resident sparse expert reference, RFC 0004."""
from dataclasses import dataclass
import os
import torch
from torch import nn
import torch.nn.functional as F
from .dense import _accum


@dataclass(frozen=True)
class Route:
    indices: torch.Tensor  # valid flattened [B,T] positions
    probabilities: torch.Tensor  # [N,E], FP32 or FP64 oracle
    selected: torch.Tensor  # [N,K]
    weights: torch.Tensor  # [N,K]


class Expert(nn.Module):
    def __init__(self,d,m,std):
        super().__init__()
        self.gate=nn.Linear(d,m,bias=False)
        self.up=nn.Linear(d,m,bias=False)
        self.down=nn.Linear(m,d,bias=False)
        for p in self.parameters(): nn.init.normal_(p,std=std)

    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))


def _dense_dispatch():
    """Opt-in MPS-oriented stable-shape expert dispatch; default off."""
    return os.environ.get("SPLOT_MOE_DENSE_DISPATCH", "0") == "1"


def _grouped_dispatch():
    """Opt-in selected-expert grouped GEMM dispatch; default off."""
    return os.environ.get("SPLOT_MOE_GROUPED_DISPATCH", "0") == "1"


def _grouped_experts(h, chosen, weights, experts, y):
    """Selected-expert segmented GEMM after a single stable sort.

    Assignments are sorted once by expert. Each active expert receives one
    contiguous segment; empty experts are never called, so their parameters
    keep ``grad is None``. Contributions are accumulated into ``y`` in expert
    order, preserving the reference's arithmetic order and routing semantics.
    """
    flat_experts = chosen.reshape(-1)
    flat_weights = weights.reshape(-1)
    rows = torch.arange(h.shape[0], device=h.device).repeat_interleave(
        chosen.shape[1])
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts.index_select(0, order)
    sorted_rows = rows.index_select(0, order)
    sorted_weights = flat_weights.index_select(0, order)
    counts = torch.bincount(sorted_experts, minlength=len(experts))
    offsets = torch.cumsum(counts, 0) - counts
    for index in counts.nonzero().flatten().tolist():
        start = int(offsets[index])
        end = start + int(counts[index])
        segment_rows = sorted_rows[start:end]
        contribution = experts[index](h.index_select(0, segment_rows)) \
            * sorted_weights[start:end, None]
        y = y.index_add(0, segment_rows, contribution)
    return y

class SparseFFN(nn.Module):
    def __init__(self,d,m,experts=8,topk=2,std=.02):
        super().__init__()
        if min(d,m,experts,topk)<1 or topk>experts: raise ValueError('invalid expert dimensions')
        self.topk=topk
        self.router=nn.Linear(d,experts,bias=False)
        nn.init.normal_(self.router.weight,std=std)
        self.experts=nn.ModuleList(Expert(d,m,std) for _ in range(experts))
        self.shared=Expert(d,m,std)
        # Opt-in logical-pass router.  Kept as an unregistered ``None`` until
        # explicitly enabled so default construction and the RNG stream are
        # byte-identical to the shared-router baseline.
        self.pass_router=None
        self.pass_routers=1
        self.fast_decode_enabled=False
        self._fast_stats={'calls':0,'fast_calls':0,'fallback_calls':0,
                          'fallback_reasons':{},'selected_id_reads':0,
                          'selected_experts':0,'reference_calls':0,
                          'reference_expert_scans':0}

    def enable_pass_router(self):
        """Clone the first-pass router for logical pass 2.

        The clone is exact, bias-free and created after the normal module tree
        so common initialization and the default RNG stream are unchanged.
        Shared/routed expert tensors are not duplicated.
        """
        if self.pass_router is not None:
            raise RuntimeError('pass router already enabled')
        # Meta construction plus to_empty consumes no RNG, so any modules
        # created later (for example ConditionalMemory) keep the shared seed.
        router=nn.Linear(self.router.in_features,self.router.out_features,
                         bias=False,device='meta',
                         dtype=self.router.weight.dtype)
        router=router.to_empty(device=self.router.weight.device)
        with torch.no_grad():
            router.weight.copy_(self.router.weight)
        router.weight.requires_grad_(self.router.weight.requires_grad)
        self.pass_router=router
        self.pass_routers=2

    def enable_fast_decode(self):
        """Explicit per-model opt-in; no env/global dispatch change."""
        self.fast_decode_enabled=True

    def disable_fast_decode(self):
        self.fast_decode_enabled=False

    def reset_fast_decode_stats(self):
        for key in self._fast_stats:
            self._fast_stats[key] = 0 if key != 'fallback_reasons' else {}

    def fast_decode_stats(self):
        return {key:(dict(value) if isinstance(value,dict) else value)
                for key,value in self._fast_stats.items()}

    def _fast_reason(self,x,valid,h):
        if not self.fast_decode_enabled:return 'disabled'
        if self.training:return 'training'
        if torch.is_grad_enabled():return 'grad_enabled'
        if _dense_dispatch() or _grouped_dispatch():return 'reference_opt_in'
        if x.shape[:2] != (1,1):return 'not_b1t1'
        if x.dtype != self.router.weight.dtype:return 'dtype_mismatch'
        if x.device != self.router.weight.device:return 'device_mismatch'
        if not x.is_contiguous() or not h.is_contiguous():return 'layout'
        if valid.shape != (1,1) or valid.dtype != torch.bool:return 'mask'
        if not bool(valid[0,0].item()):return 'invalid_token'
        if h.shape != (1,x.shape[-1]):return 'shape'
        return None

    def _fast_decode(self,h,chosen,w,y):
        # One selected-ID read; one weight read; only selected experts run.
        selected=chosen[0].tolist();weights=w[0].tolist()
        if len(selected)!=self.topk or len(weights)!=self.topk:
            raise RuntimeError('fast decode route shape mismatch')
        order=sorted(set(int(value) for value in selected))
        for expert_id in order:
            slots=[i for i,value in enumerate(selected) if int(value)==expert_id]
            weight=sum(weights[i] for i in slots)
            y=y+_accum(self.experts[expert_id](h))*weight
        self._fast_stats['fast_calls']+=1
        self._fast_stats['selected_id_reads']+=1
        self._fast_stats['selected_experts']+=len(order)
        return y

    def forward(self,x,valid,*,pass_id=1):
        if x.ndim!=3 or valid.shape!=x.shape[:2] or valid.dtype!=torch.bool:
            raise ValueError('expected [B,T,d] and bool valid [B,T]')
        if type(pass_id) is not int or pass_id not in (1,2):
            raise ValueError('pass_id must be logical pass 1 or 2')
        if pass_id==2 and self.pass_router is None:
            raise ValueError('logical pass 2 requires an enabled pass router')
        router=self.router if pass_id==1 else self.pass_router
        flat=x.reshape(-1,x.shape[-1]); ix=valid.reshape(-1).nonzero().flatten()
        h=flat.index_select(0,ix)
        # FP32 router computation even under autocast; preserve FP64 for oracle.
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits=F.linear(_accum(h),_accum(router.weight))
            p=logits.softmax(-1)
            chosen=p.argsort(dim=-1,descending=True,stable=True)[:,:self.topk]
            w=p.gather(1,chosen); w=w/w.sum(-1,keepdim=True)
        route=Route(ix,p,chosen,w)
        if not ix.numel(): return torch.zeros_like(x),route
        self._fast_stats['calls']+=1
        reason=self._fast_reason(x,valid,h)
        if reason is not None:
            self._fast_stats['fallback_calls']+=1
            self._fast_stats['reference_calls']+=1
            self._fast_stats['reference_expert_scans']+=len(self.experts)
            self._fast_stats['fallback_reasons'][reason]=self._fast_stats['fallback_reasons'].get(reason,0)+1
        y=_accum(self.shared(h))
        if reason is None:
            y=self._fast_decode(h,chosen,w,y)
        elif _grouped_dispatch():
            if _dense_dispatch():
                raise ValueError('dense and grouped MoE dispatch are mutually exclusive')
            y=_grouped_experts(_accum(h),chosen,_accum(w),self.experts,y)
        elif _dense_dispatch():
            # Opt-in stable-shape dispatch: same routes and math, no dynamic gather.
            for e,expert in enumerate(self.experts):
                weight=(w*(chosen==e)).sum(-1)
                y=y+_accum(expert(h))*weight[:,None]
        else:
            for e,expert in enumerate(self.experts):
                rows,slots=(chosen==e).nonzero(as_tuple=True)
                if rows.numel():
                    contribution=_accum(expert(h.index_select(0,rows)))*w[rows,slots,None]
                    y=y.index_add(0,rows,contribution)
        return torch.zeros_like(flat).index_copy(0,ix,y.to(flat.dtype)).reshape_as(x),route


def balance_loss(records):
    """Mean over physical pools; aggregate valid assignments across all passes."""
    pools={}
    for (_,_,block),route in records: pools.setdefault(block,[]).append(route)
    losses=[]
    for routes in pools.values():
        p=torch.cat([r.probabilities for r in routes]); ids=torch.cat([r.selected for r in routes])
        e=p.shape[-1]
        if not p.shape[0]: losses.append(p.sum()*0); continue
        f=torch.bincount(ids.flatten(),minlength=e).to(p.dtype)/ids.numel()
        losses.append(e*(f*p.mean(0)).sum())
    if not losses: raise ValueError('no physical routing pools')
    return torch.stack(losses).mean()


@torch.no_grad()
def routing_summary(records,document_ids,position_ids):
    """Per-pass loads, entropy and same-document temporal/depth overlap (no raw text)."""
    result={}; previous={}
    for key,r in records:
        _,depth,block=key; n,e=r.probabilities.shape; k=r.selected.shape[-1]
        ids=torch.full((*document_ids.shape,k),-1,device=document_ids.device,dtype=torch.long)
        ids.reshape(-1,k)[r.indices]=r.selected
        loads=torch.bincount(r.selected.flatten(),minlength=e)
        # Flatten matched pairs after mask; use explicit indexing for [B,T,K].
        def pair(a,b,mask):
            aa,bb=a[mask],b[mask]
            return (aa[:,:,None]==bb[:,None,:]).any(-1).float().mean().item() if aa.numel() else None
        valid=ids[...,0]>=0
        temporal=valid[:,1:]&valid[:,:-1]&document_ids[:,1:].eq(document_ids[:,:-1])&position_ids[:,1:].eq(position_ids[:,:-1]+1)
        old=previous.get(block)
        result[key]={'tokens':n,'assignments':loads.tolist(),'dead':int(loads.eq(0).sum()),
                     'entropy':(-torch.special.xlogy(r.probabilities,r.probabilities).sum(-1).mean()).item() if n else None,
                     'time_overlap':pair(ids[:,1:],ids[:,:-1],temporal),
                     'depth_overlap':pair(ids,old,valid & old[...,0].ge(0)) if old is not None else None}
        previous[block]=ids
    return result
