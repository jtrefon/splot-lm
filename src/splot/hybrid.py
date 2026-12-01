"""Shared 3 GDN + 1 gated GQA core, dense FFNs, native MTP."""
from torch import nn
from .dense import GQA
from .delta_graph import DeltaGraphPool
from .gdn import GatedDeltaNet, delta_chunk64
from .mtp import MTPLM


class HybridLM(MTPLM):
    def __init__(self,config):
        if (config.prelude,config.core,config.coda)!=(2,4,2):
            raise ValueError('hybrid reference requires 2/4/2 topology')
        super().__init__(config)
        c=config.dense
        for block in self.core[:3]:
            block.attn=GatedDeltaNet(c,algorithm=config.gdn_algorithm)
        self.core[3].attn=GQA(c,gated=True)
        for m in self.core[3].attn.modules():
            if isinstance(m,nn.Linear): nn.init.normal_(m.weight,std=c.init_std)
        self._delta_graph_pool = None

    def enable_delta_graph(self, *, length, pool_size, budget_bytes=None,
                           capture_limit_bytes=None, reserve_bytes=None,
                           safety_bytes=None, state_requires_grad=False,
                           warmup_iters=1, device=None):
        """Opt in to a bounded per-model chunk64 graph pool.

        The pool is attached to every GDN layer, is never part of
        ``state_dict`` and must be rebuilt after loading a checkpoint.
        Unsupported calls fall back to the exact eager kernel.
        """
        if self._delta_graph_pool is not None:
            raise RuntimeError('delta graph pool already enabled')
        gdn_layers = [module for module in self.modules()
                      if isinstance(module, GatedDeltaNet)]
        if len(gdn_layers) != 3:
            raise RuntimeError('expected exactly three GDN layers')
        c = self.config.dense
        target = next(self.parameters()).device if device is None else device
        kwargs = {}
        if reserve_bytes is not None:
            kwargs['reserve_bytes'] = reserve_bytes
        if safety_bytes is not None:
            kwargs['safety_bytes'] = safety_bytes
        pool = DeltaGraphPool(
            length=length, heads=c.q_heads, dim=c.head_dim,
            pool_size=pool_size, eager=delta_chunk64, device=target,
            budget_bytes=budget_bytes,
            capture_limit_bytes=capture_limit_bytes,
            state_requires_grad=state_requires_grad,
            warmup_iters=warmup_iters, **kwargs)
        for layer in gdn_layers:
            layer.set_delta_graph(pool)
        self._delta_graph_pool = pool
        return pool

    def disable_delta_graph(self):
        pool = self._delta_graph_pool
        if pool is not None:
            if pool.active or pool.pending:
                raise RuntimeError(
                    'cannot disable delta graph during an active step or pending backward')
            pool.close()
        for module in self.modules():
            if isinstance(module, GatedDeltaNet):
                module.clear_delta_graph()
        self._delta_graph_pool = None

    def begin_delta_graph_step(self):
        pool = self._delta_graph_pool
        return None if pool is None else pool.begin_step()

    def end_delta_graph_step(self):
        pool = self._delta_graph_pool
        if pool is not None:
            pool.end_step()

    def abort_delta_graph_step(self):
        pool = self._delta_graph_pool
        if pool is not None:
            pool.abort_step()

    def delta_graph_stats(self):
        pool = self._delta_graph_pool
        return None if pool is None else pool.stats()

    def parameter_count(self):
        c=self.config.dense
        d,h,D=c.width,c.q_heads,c.head_dim
        q,kv=h*D,c.kv_heads*D
        gqa=d*(2*q+2*kv)
        gdn=d*(5*q+2*h)+12*q+2*h+D
        return super().parameter_count()+3*(gdn-gqa)+d*q
