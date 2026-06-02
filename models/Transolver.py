import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import trunc_normal_
from layers.Physics_Attention import Physics_Attention_Irregular_Mesh
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_1D
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_2D
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_3D
import torch.utils.checkpoint as checkpoint
from models.retrieval_adapter import RetrievalAdapter

PHYSICS_ATTENTION = {
    'unstructured': Physics_Attention_Irregular_Mesh,
    'structured_1D': Physics_Attention_Structured_Mesh_1D,
    'structured_2D': Physics_Attention_Structured_Mesh_2D,
    'structured_3D': Physics_Attention_Structured_Mesh_3D
}

ACTIVATION = {
    'gelu': nn.GELU,
    'tanh': nn.Tanh,
    'sigmoid': nn.Sigmoid,
    'relu': nn.ReLU,
    'leaky_relu': nn.LeakyReLU(0.1),
    'softplus': nn.Softplus,
    'ELU': nn.ELU,
    'silu': nn.SiLU
}


class MLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()

        if act in ACTIVATION.keys():
            act = ACTIVATION[act]
        else:
            raise NotImplementedError
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class Transolver_block(nn.Module):
    """Transolver encoder block."""

    def __init__(
            self,
            num_heads: int,
            hidden_dim: int,
            dropout: float,
            act='gelu',
            mlp_ratio=4,
            last_layer=False,
            out_dim=1,
            slice_num=32,
            geotype='unstructured',
            shapelist=None
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)

        self.Attn = PHYSICS_ATTENTION[geotype](hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                               dropout=dropout, slice_num=slice_num, shapelist=shapelist)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        else:
            return fx


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Transolver'
        self.args = args
        self.use_retrieval_adapter = bool(getattr(args, "use_retrieval_adapter", 0))
        self.retrieval_adapter_mode = getattr(args, "retrieval_adapter_mode", "point_hidden")
        ## embedding
        self.preprocess = MLP(args.fun_dim + args.space_dim, args.n_hidden * 2, args.n_hidden,
                              n_layers=0, res=False, act=args.act)

        ## models
        self.blocks = nn.ModuleList(
            [
                Transolver_block(
                    num_heads=args.n_heads,
                    hidden_dim=args.n_hidden,
                    dropout=args.dropout,
                    act=args.act,
                    mlp_ratio=args.mlp_ratio,
                    out_dim=args.out_dim,
                    slice_num=args.slice_num,
                    last_layer=(idx == args.n_layers - 1),
                    geotype=args.geotype,
                    shapelist=args.shapelist,
                )
                for idx in range(args.n_layers)
            ]
        )
        self.placeholder = nn.Parameter((1 / (args.n_hidden)) * torch.rand(args.n_hidden, dtype=torch.float))
        if self.use_retrieval_adapter:
            if self.retrieval_adapter_mode != "point_hidden":
                raise ValueError("Local retrieval adapter currently supports retrieval_adapter_mode='point_hidden' only.")
            self.retrieval_adapter = RetrievalAdapter(
                hidden_dim=args.n_hidden,
                adapter_dim=args.retrieval_adapter_dim,
                num_heads=args.retrieval_adapter_heads,
                zero_init=bool(args.retrieval_adapter_zero_init),
                dropout=args.dropout,
            )
            self.demo_hidden_proj = nn.Sequential(
                nn.Linear(args.n_hidden * 3, args.n_hidden),
                nn.GELU(),
                nn.Linear(args.n_hidden, args.n_hidden),
            )
            self.demo_label_proj = nn.Sequential(
                nn.Linear(args.out_dim * 4, args.n_hidden),
                nn.GELU(),
                nn.Linear(args.n_hidden, args.n_hidden),
            )
            self.demo_token_proj = nn.Sequential(
                nn.Linear(args.n_hidden * 2, args.n_hidden),
                nn.GELU(),
                nn.Linear(args.n_hidden, args.n_hidden),
            )
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @staticmethod
    def _summarize_tokens(tokens):
        return torch.cat(
            [
                tokens.mean(dim=1),
                tokens.std(dim=1, unbiased=False),
                tokens.max(dim=1).values,
            ],
            dim=-1,
        )

    def build_demo_tokens(self, demo_hidden, field_stats=None):
        demo_summary = self.demo_hidden_proj(self._summarize_tokens(demo_hidden))
        if field_stats is None:
            return demo_summary
        label_summary = self.demo_label_proj(field_stats)
        return self.demo_token_proj(torch.cat([demo_summary, label_summary], dim=-1))

    def encode_demo_tokens(self, x, fx, field_stats=None):
        bundle = self.forward_features(
            x,
            fx,
            retrieval_context=None,
            apply_retrieval_adapter=False,
            return_feature_bundle=True,
        )
        demo_hidden = bundle["pre_head_hidden"]
        return self.build_demo_tokens(demo_hidden, field_stats=field_stats)

    def fuse_retrieval_context(self, hidden, retrieval_context):
        if not self.use_retrieval_adapter or retrieval_context is None:
            return hidden
        return self.retrieval_adapter(hidden, retrieval_context)

    def _prepare_inputs(self, x, fx):
        if getattr(self.args, "unified_pos", False):
            x = self.pos.repeat(x.shape[0], 1, 1)
        if fx is not None:
            fx = torch.cat((x, fx), -1)
            fx = self.preprocess(fx)
        else:
            fx = self.preprocess(x)
        fx = fx + self.placeholder[None, None, :]
        return fx

    def forward_features(
        self,
        x,
        fx,
        retrieval_context=None,
        apply_retrieval_adapter=True,
        return_feature_bundle=False,
    ):
        hidden = self._prepare_inputs(x, fx)
        for idx, block in enumerate(self.blocks[:-1]):
            if self.args.checkpoint:
                hidden = checkpoint.checkpoint(block, hidden)
            else:
                hidden = block(hidden)
            if idx == 0 and apply_retrieval_adapter and retrieval_context is not None and self.use_retrieval_adapter:
                hidden = self.fuse_retrieval_context(hidden, retrieval_context)

        penultimate = hidden
        final_block = self.blocks[-1]
        if self.args.checkpoint:
            out = checkpoint.checkpoint(final_block, penultimate)
        else:
            out = final_block(penultimate)

        if return_feature_bundle:
            return {
                "output": out,
                "pre_head_hidden": penultimate,
            }
        return out

    def structured_geo(self, x, fx, retrieval_context=None):
        return self.forward_features(
            x,
            fx,
            retrieval_context=retrieval_context,
            apply_retrieval_adapter=True,
            return_feature_bundle=False,
        )

    def unstructured_geo(self, x, fx, retrieval_context=None):
        return self.forward_features(
            x,
            fx,
            retrieval_context=retrieval_context,
            apply_retrieval_adapter=True,
            return_feature_bundle=False,
        )

    def forward(self, x, fx, retrieval_context=None):
        if self.args.geotype == 'unstructured':
            return self.unstructured_geo(x, fx, retrieval_context=retrieval_context)
        else:
            return self.structured_geo(x, fx, retrieval_context=retrieval_context)
