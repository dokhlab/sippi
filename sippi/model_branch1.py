import torch
import torch.nn as nn

N_NODE_FEAT = 58
N_EDGE_GEO = 4
N_EDGE_CHEM = 19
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


class SIPPINet(nn.Module):
    def __init__(
        self,
        d=32,
        n_layers=3,
        use_spatial=True,
        use_bipartite=False,
        use_chem=False,
        use_hier=False,
        dropout=0.1,
        use_esm=True,
        esm_dim=1280,
        use_esmif=False,
        esmif_dim=512,
    ):
        super().__init__()
        self.d = d
        self.use_spatial = use_spatial
        self.use_bipartite = use_bipartite
        self.use_chem = use_chem
        self.use_hier = use_hier
        self.use_esm = use_esm
        self.use_esmif = use_esmif

        self.enc = nn.Sequential(nn.Linear(N_NODE_FEAT, d), nn.LayerNorm(d), nn.GELU())
        self.esm_proj = (
            nn.Sequential(nn.LayerNorm(esm_dim), nn.Linear(esm_dim, d), nn.GELU()) if use_esm else None
        )
        self.esmif_proj = (
            nn.Sequential(nn.LayerNorm(esmif_dim), nn.Linear(esmif_dim, d), nn.GELU()) if use_esmif else None
        )

        geo_dim = 3 + N_RBF
        bp_dim = geo_dim + (N_EDGE_CHEM if use_chem else 0)
        self.seq_l = nn.ModuleList([EdgeConv(d, geo_dim) for _ in range(n_layers)])
        self.sp_l = nn.ModuleList([EdgeConv(d, geo_dim) for _ in range(n_layers)]) if use_spatial else None
        self.bp_l = nn.ModuleList([EdgeConv(d, bp_dim) for _ in range(n_layers)]) if use_bipartite else None
        self.upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), mlp(d, 2 * d, d)) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

        n_zone = 3 if use_hier else 1
        rd = 3 * d * n_zone
        if use_bipartite:
            rd += 3 * d + N_RBF + 1
            if use_chem:
                rd += 2 * N_EDGE_CHEM
        self.gate = nn.Sequential(nn.Linear(rd, rd), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(rd), mlp(rd, 2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))

    def forward(self, b):
        x, nm = b["x"], b["node_mask"]
        B, P, _ = x.shape
        he = self.enc(x)
        if self.use_esm:
            he = he + self.esm_proj(b["esm"])
        if self.use_esmif:
            he = he + self.esmif_proj(b["esmif"])
        h = he.reshape(B * P, self.d)
        flat_mask = nm.reshape(B * P)
        h = h * flat_mask[:, None]

        ei, et = b["edge_index"], b["edge_type"]
        geo = b["edge_geo"]
        gfeat = torch.cat([geo[:, :3], rbf(geo[:, 3])], dim=-1)
        sel = {k: (et == k) for k in (EDGE_SEQ, EDGE_SPATIAL, EDGE_BIPARTITE)}
        bp_feat = gfeat[sel[EDGE_BIPARTITE]]
        if self.use_chem:
            bp_feat = torch.cat([bp_feat, b["edge_chem"][sel[EDGE_BIPARTITE]]], dim=-1)

        for i in range(len(self.seq_l)):
            m = self.seq_l[i](h, ei[sel[EDGE_SEQ]], gfeat[sel[EDGE_SEQ]], B * P)
            if self.sp_l is not None:
                m = m + self.sp_l[i](h, ei[sel[EDGE_SPATIAL]], gfeat[sel[EDGE_SPATIAL]], B * P)
            if self.bp_l is not None:
                m = m + self.bp_l[i](h, ei[sel[EDGE_BIPARTITE]], bp_feat, B * P)
            h = h + self.drop(self.upd[i](m))
            h = h * flat_mask[:, None]

        h = h.reshape(B, P, self.d)
        parts = []
        groups = [(b["zone"] == 1), (b["zone"] == 2), nm] if self.use_hier else [nm]
        for g in groups:
            g = (g & nm).unsqueeze(-1).to(h.dtype)
            s = (h * g).sum(1)
            cnt = g.sum(1).clamp(min=1.0)
            mx = (h + (g - 1) * 1e4).max(1).values
            parts += [s, s / cnt, mx]

        if self.use_bipartite:
            eb = b["edge_batch"][sel[EDGE_BIPARTITE]]
            n_bp = int(sel[EDGE_BIPARTITE].sum())
            es = torch.zeros(B, self.d, device=h.device, dtype=h.dtype)
            cnt = torch.zeros(B, 1, device=h.device, dtype=h.dtype)
            dsum = torch.zeros(B, N_RBF, device=h.device, dtype=h.dtype)
            if n_bp:
                hs = h.reshape(B * P, self.d)
                e = ei[sel[EDGE_BIPARTITE]]
                em = hs[e[:, 0]] * hs[e[:, 1]]
                es.index_add_(0, eb, em)
                cnt.index_add_(0, eb, torch.ones(n_bp, 1, device=h.device, dtype=h.dtype))
                dsum.index_add_(0, eb, rbf(geo[sel[EDGE_BIPARTITE]][:, 3]))
            parts += [
                es,
                es / cnt.clamp(min=1.0),
                torch.log1p(cnt).expand(B, 1),
                dsum,
                torch.zeros(B, self.d, device=h.device, dtype=h.dtype),
            ]
            if self.use_chem:
                ch = b["edge_chem"][sel[EDGE_BIPARTITE]]
                cs = torch.zeros(B, N_EDGE_CHEM, device=h.device, dtype=h.dtype)
                if n_bp:
                    cs.index_add_(0, eb, ch)
                parts += [cs, cs / cnt.clamp(min=1.0)]

        z = torch.cat(parts, dim=-1)
        z = z * self.gate(z)
        return self.head(z).squeeze(-1)


def weighted_huber(pred, y, w, delta=1.0):
    e = pred - y
    a = e.abs()
    l = torch.where(a <= delta, 0.5 * e**2, delta * (a - 0.5 * delta))
    return (l * w).sum() / w.sum().clamp(min=1e-8)
