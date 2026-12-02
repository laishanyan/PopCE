
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_pretrained import BertModel
import numpy as np
import copy
from einops import rearrange

class Bert(nn.Module):
    def __init__(self, config):
        super(Bert, self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path)
        self.dropout = nn.Dropout(config.dropout)
        self.query = nn.Parameter(torch.randn(config.dim_model) * 0.02)  # (D,)
        self.q_proj = nn.Linear(config.dim_model, config.dim_model)
        self.k_proj = nn.Linear(config.dim_model, config.dim_model)
        self.v_proj = nn.Linear(config.dim_model, config.dim_model)
        self.out = nn.Sequential(
            nn.Linear(config.dim_model, config.dim_model),
            nn.Dropout(0.2),
        )

        self.ln = nn.LayerNorm(config.dim_model)

    def build_cls(self,token):
        B, N, D = token.shape
        q = self.q_proj(self.query).view(1, 1, D).expand(B, 1, D)  # (B,1,D)
        k = self.k_proj(token)  # (B,N,D)
        v = self.v_proj(token)  # (B,N,D)

        # scaled dot-product attention over tokens
        attn_logits = torch.einsum("bqd,bnd->bqn", q, k) / (D ** 0.5)
        attn = F.softmax(attn_logits, dim=-1)  # (B,1,N)
        pooled = torch.einsum("bqn,bnd->bqd", attn, v).squeeze(1)  # (B,D)

        cls_token = self.out(pooled)
        return cls_token

    def forward(self, x, mask):
        out, _ = self.bert(x, attention_mask=mask, output_all_encoded_layers=False)
        cls_token = self.build_cls(out)
        return out, cls_token