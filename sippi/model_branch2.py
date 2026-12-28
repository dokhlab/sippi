import math
import torch
import torch.nn as nn

N_NODE_FEAT = 58
N_EDGE_GEO = 4
N_RBF = 16

EDGE_SEQ, EDGE_SPATIAL, EDGE_BIPARTITE = 0, 1, 2


def rbf(d, dmin=0.0, dmax=20.0, n=N_RBF):
    mu = torch.linspace(dmin, dmax, n, device=d.device, dtype=d.dtype)
    sigma = (dmax - dmin) / n
    return torch.exp(-((d[..., None] - mu) / sigma) ** 2)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class EdgeConv(nn.Module):
    def __init__(self, d, n_edge_feat):
        super().__init__()
        self.msg = mlp(2 * d + n_edge_feat, 2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, edge_feat, n_nodes):
        if edge_index.numel() == 0:
            return torch.zeros_like(h)
        src, dst = edge_index[:, 0], edge_index[:, 1]
        m = self.msg(torch.cat([h[src], h[dst], edge_feat], dim=-1))
        out = torch.zeros(n_nodes, h.shape[-1], device=h.device, dtype=h.dtype)
        out.index_add_(0, dst, m)
        return self.norm(out)


class CrossInterfaceAttn3D(nn.Module):
    def __init__(self, esm_dim=1280, d_node=32, d_attn=64, n_heads=4, dropout=0.25):
        super().__init__()
        assert d_attn % n_heads == 0
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads

        self.esm_in = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Dropout(dropout),
            nn.Linear(esm_dim, d_attn),
            nn.GELU(),
            nn.LayerNorm(d_attn),
        )
        self.q_proj = nn.Linear(d_attn, d_attn)
        self.k_proj = nn.Linear(d_attn, d_attn)
        self.v_proj = nn.Linear(d_attn, d_attn)
        self.dist_bias = nn.Sequential(
            nn.Linear(N_RBF, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.attn_drop = nn.Dropout(dropout)

        self.ctx_to_node = nn.Linear(d_attn, d_node)
        nn.init.zeros_(self.ctx_to_node.weight)
        nn.init.zeros_(self.ctx_to_node.bias)

        self.compat_head = nn.Sequential(
            nn.LayerNorm(4 * d_attn),
            nn.Dropout(dropout),
            nn.Linear(4 * d_attn, d_attn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_attn, 1),
        )
        nn.init.zeros_(self.compat_head[-1].weight)
        nn.init.zeros_(self.compat_head[-1].bias)

    def forward(self, esm, node_mask, edge_index, edge_type, edge_geo, return_attn=False):
        B, P, _ = esm.shape
        dev = esm.device
        dtype = esm.dtype

        u = self.esm_in(esm) * node_mask.unsqueeze(-1).to(dtype)

        bp_sel = edge_type == EDGE_BIPARTITE
        e_bp = edge_index[bp_sel]
        d_bp = edge_geo[bp_sel, 3]

        adj_mask = torch.zeros(B, P, P, device=dev, dtype=torch.bool)
        bias = torch.zeros(B, P, P, self.n_heads, device=dev, dtype=dtype)
        if e_bp.numel() > 0:
            src_flat = e_bp[:, 0]
            dst_flat = e_bp[:, 1]
            b_idx = dst_flat // P
            dst_local = dst_flat % P
            src_local = src_flat % P
            adj_mask[b_idx, dst_local, src_local] = True
            edge_b = self.dist_bias(rbf(d_bp))
            bias[b_idx, dst_local, src_local] = edge_b

        has_bp = adj_mask.any(dim=-1) & node_mask

        Q = self.q_proj(u).view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(u).view(B, P, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(u).view(B, P, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + bias.permute(0, 3, 1, 2)

        safe_mask = adj_mask.unsqueeze(1)
        logits = logits.masked_fill(~safe_mask, -1e9)
        attn = torch.softmax(logits, dim=-1)
        attn = attn * safe_mask.to(dtype)
        attn_out = attn
        attn = self.attn_drop(attn)

        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, P, self.d_attn)
        ctx = ctx * has_bp.unsqueeze(-1).to(dtype)

        node_delta = self.ctx_to_node(ctx) * has_bp.unsqueeze(-1).to(dtype)

        prod = u * ctx
        diff = (u - ctx).abs()
        pair_f = torch.cat([prod, diff], dim=-1) * has_bp.unsqueeze(-1).to(dtype)

        cnt = has_bp.sum(dim=1, keepdim=True).to(dtype).clamp(min=1.0)
        p_mean = pair_f.sum(dim=1) / cnt
        p_sum_scaled = pair_f.sum(dim=1) / 30.0
        compat_vec = torch.cat([p_mean, p_sum_scaled], dim=-1)
        compat_delta = self.compat_head(compat_vec).squeeze(-1)

        if return_attn:
            return node_delta, compat_delta, attn_out
        return node_delta, compat_delta


class SIPPICrossAttn3D(nn.Module):
    def __init__(
        self,
        d=32,
        n_layers=3,
        dropout=0.1,
        esm_dim=1280,
        d_attn=64,
        n_heads=4,
        attn_dropout=0.25,
    ):
        super().__init__()
        self.d = d

        self.enc = nn.Sequential(nn.Linear(N_NODE_FEAT, d), nn.LayerNorm(d), nn.GELU())
        self.esm_proj = nn.Sequential(nn.LayerNorm(esm_dim), nn.Linear(esm_dim, d), nn.GELU())
        geo_dim = 3 + N_RBF
        self.seq_l = nn.ModuleList([EdgeConv(d, geo_dim) for _ in range(n_layers)])
        self.sp_l = nn.ModuleList([EdgeConv(d, geo_dim) for _ in range(n_layers)])
        self.upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), mlp(d, 2 * d, d)) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

        rd = 3 * d
        self.gate = nn.Sequential(nn.Linear(rd, rd), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(rd), mlp(rd, 2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))

        self.cross_attn = CrossInterfaceAttn3D(
            esm_dim=esm_dim,
            d_node=d,
            d_attn=d_attn,
            n_heads=n_heads,
            dropout=attn_dropout,
        )

    def forward(self, b, return_attn=False):
        x, nm = b["x"], b["node_mask"]
        B, P, _ = x.shape

        if return_attn:
            node_delta, compat_delta, attn = self.cross_attn(
                b["esm"], nm, b["edge_index"], b["edge_type"], b["edge_geo"], return_attn=True
            )
        else:
            node_delta, compat_delta = self.cross_attn(
                b["esm"], nm, b["edge_index"], b["edge_type"], b["edge_geo"]
            )
            attn = None

        he = self.enc(x) + self.esm_proj(b["esm"]) + node_delta
        h = he.reshape(B * P, self.d)
        flat_mask = nm.reshape(B * P)
        h = h * flat_mask[:, None]

        ei, et = b["edge_index"], b["edge_type"]
        geo = b["edge_geo"]
        gfeat = torch.cat([geo[:, :3], rbf(geo[:, 3])], dim=-1)
        sel_seq = et == EDGE_SEQ
        sel_sp = et == EDGE_SPATIAL

        for i in range(len(self.seq_l)):
            m = self.seq_l[i](h, ei[sel_seq], gfeat[sel_seq], B * P)
            m = m + self.sp_l[i](h, ei[sel_sp], gfeat[sel_sp], B * P)
            h = h + self.drop(self.upd[i](m))
            h = h * flat_mask[:, None]

        h = h.reshape(B, P, self.d)
        g = nm.unsqueeze(-1).to(h.dtype)
        s = (h * g).sum(1)
        cnt = g.sum(1).clamp(min=1.0)
        mx = (h + (g - 1) * 1e4).max(1).values
        z = torch.cat([s, s / cnt, mx], dim=-1)
        z = z * self.gate(z)
        pred = self.head(z).squeeze(-1) + compat_delta
        if return_attn:
            return pred, attn
        return pred


def weighted_huber(pred, y, w, delta=1.0):
    e = pred - y
    a = e.abs()
    l = torch.where(a <= delta, 0.5 * e**2, delta * (a - 0.5 * delta))
    return (l * w).sum() / w.sum().clamp(min=1e-8)
