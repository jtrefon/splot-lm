"""Full SPLOT all-resident reference: hybrid mixing, recurrence, MoE and MTP."""
from dataclasses import dataclass
from .hybrid import HybridLM
from .mtp import MTPOutput
from .moe import SparseFFN, balance_loss


@dataclass(frozen=True)
class SparseOutput(MTPOutput):
    balance_loss: object


class SPLOTLM(HybridLM):
    def __init__(self,config,*,expert_intermediate=None,pass_routers=1):
        if type(pass_routers) is not int or pass_routers not in (1,2):
            raise ValueError('pass_routers must be 1 or 2')
        super().__init__(config)
        c=config.dense
        self.pass_routers=pass_routers
        self.expert_intermediate=c.intermediate//2 if expert_intermediate is None else expert_intermediate
        if type(self.expert_intermediate) is not int or self.expert_intermediate<1:
            raise ValueError('invalid expert width')
        for block in self.core:
            del block.gate,block.up,block.down
            block.moe=SparseFFN(c.width,self.expert_intermediate,std=c.init_std)
        if pass_routers==2:
            # Create every clone after the complete baseline module tree so
            # common tensors keep the exact shared initialization/RNG stream.
            for block in self.core:
                block.moe.enable_pass_router()

    def _check_pass_routers(self,loops):
        if self.pass_routers==2 and type(loops) is int and loops>2:
            raise ValueError('pass-specific routing supports logical passes 1 and 2 only')

    def enable_sparse_fast_decode(self):
        """Explicit per-model opt-in; default path remains the reference."""
        for module in self.modules():
            if isinstance(module,SparseFFN): module.enable_fast_decode()

    def disable_sparse_fast_decode(self):
        for module in self.modules():
            if isinstance(module,SparseFFN): module.disable_fast_decode()

    def reset_sparse_fast_decode_stats(self):
        for module in self.modules():
            if isinstance(module,SparseFFN): module.reset_fast_decode_stats()

    def sparse_fast_decode_stats(self):
        return {name:module.fast_decode_stats() for name,module in self.named_modules()
                if isinstance(module,SparseFFN)}

    def parameter_count(self):
        c=self.config.dense
        value=super().parameter_count()+4*(9*3*c.width*self.expert_intermediate+8*c.width-3*c.width*c.intermediate)
        if self.pass_routers==2:
            value+=sum(block.moe.pass_router.weight.numel() for block in self.core)
        return value

    def _apply_block(self,block,x,positions,plans,previous,gamma,valid,key):
        if key[0]!='C': return super()._apply_block(block,x,positions,plans,previous,gamma,valid,key)
        y,state=block.attn(block.n1(x),positions,plans,previous)
        x=x+gamma*y
        y,route=block.moe(block.n2(x),valid,
                          pass_id=key[1] if self.pass_routers==2 else 1)
        return x+gamma*y,state,route

    def forward(self,*args,**kwargs):
        loops=kwargs.get('loops',None)
        loops=self.config.default_loops if loops is None else loops
        self._check_pass_routers(loops)
        o=super().forward(*args,**kwargs)
        return SparseOutput(o.logits,o.hidden,o.cache,o.offset2,balance_loss(o.routing),routing=o.routing)
