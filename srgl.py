# srgl.py (v2) — Disentangled SRGL for RecBole, with DECOUPLED routing head.
#
# Key change vs v1: the alignment/diversity losses act on a PROJECTED routing
# space (route_proj), NOT directly on the score-bearing edge u*i. This stops the
# clustering objective from collapsing the ranking geometry.
#
# Guarantee: beta_align=0 AND gamma_div=0  ==>  exact LightGCN (strong floor).

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_uniform_initialization
from recbole.model.loss import BPRLoss, EmbLoss
from recbole.utils import InputType


class SRGL(GeneralRecommender):
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super(SRGL, self).__init__(config, dataset)

        self.latent_dim = config["embedding_size"]
        self.n_layers = config["n_layers"]
        self.reg_weight = config["reg_weight"]

        self.K = config["n_prototypes"]
        self.tau = config["tau"]
        self.beta = config["beta_align"]
        self.gamma = config["gamma_div"]
        self.routing_dim = config["routing_dim"]
        # if True, routing gradients do NOT flow back into score embeddings
        # (pure interpretability head: zero accuracy cost by construction).
        self.route_detach = config["route_detach"]

        self.user_embedding = nn.Embedding(self.n_users, self.latent_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.latent_dim)

        # ---- DECOUPLED routing head ----
        self.route_proj = nn.Linear(self.latent_dim, self.routing_dim, bias=False)
        self.prototypes = nn.Parameter(torch.empty(self.K, self.routing_dim))
        nn.init.xavier_uniform_(self.prototypes)

        self.mf_loss = BPRLoss()
        self.reg_loss = EmbLoss()

        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        self.norm_adj = self._build_norm_adj().to(self.device)

        self.restore_user_e = None
        self.restore_item_e = None
        self.apply(xavier_uniform_initialization)
        self.other_parameter_name = ["restore_user_e", "restore_item_e"]

    def _build_norm_adj(self):
        inter = self.interaction_matrix
        inter_t = inter.transpose().tocoo()
    
        # Build COO directly without dok_matrix
        n = self.n_users + self.n_items
    
        rows = np.concatenate([inter.row, inter_t.row + self.n_users])
        cols = np.concatenate([inter.col + self.n_users, inter_t.col])
        data = np.ones(len(rows), dtype=np.float32)
    
        A = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
    
        # D^-1/2 A D^-1/2
        deg = np.array(A.sum(axis=1)).flatten()
        d_inv = np.power(deg, -0.5, where=deg != 0)
        d_inv[np.isinf(d_inv)] = 0.0
        D = sp.diags(d_inv)
        L = sp.coo_matrix(D @ A @ D)
    
        idx = torch.LongTensor(np.array([L.row, L.col]))
        vals = torch.FloatTensor(L.data)
        return torch.sparse_coo_tensor(idx, vals, torch.Size(L.shape))

    def forward(self):
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        embs = [ego]
        x = ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.norm_adj, x)
            embs.append(x)
        out = torch.stack(embs, dim=1).mean(dim=1)          # layer combination
        return torch.split(out, [self.n_users, self.n_items])

    def _route(self, edge):
        z = edge.detach() if self.route_detach else edge
        z = self.route_proj(z)                               # -> routing space
        e = F.normalize(z, dim=-1)
        c = F.normalize(self.prototypes, dim=-1)
        sim = e @ c.t()
        P = F.softmax(sim / self.tau, dim=-1)
        return e, c, P

    def calculate_loss(self, interaction):
        if self.restore_user_e is not None:
            self.restore_user_e, self.restore_item_e = None, None

        user = interaction[self.USER_ID]
        pos = interaction[self.ITEM_ID]
        neg = interaction[self.NEG_ITEM_ID]

        user_all, item_all = self.forward()
        u_e, pos_e, neg_e = user_all[user], item_all[pos], item_all[neg]

        # ranking is decided here, on the UNTOUCHED score embeddings
        pos_s = (u_e * pos_e).sum(-1)
        neg_s = (u_e * neg_e).sum(-1)
        bpr = self.mf_loss(pos_s, neg_s)
        reg = self.reg_loss(self.user_embedding(user),
                            self.item_embedding(pos),
                            self.item_embedding(neg))
        loss = bpr + self.reg_weight * reg

        # auxiliary disentanglement, only if switched on (else == LightGCN)
        if self.beta > 0 or self.gamma > 0:
            e, c, P = self._route(u_e * pos_e)
            if self.beta > 0:
                d2 = ((e.unsqueeze(1) - c.unsqueeze(0)) ** 2).sum(-1)
                loss = loss + self.beta * (P * d2).sum(-1).mean()
            if self.gamma > 0:
                pbar = P.mean(0)
                loss = loss + self.gamma * (pbar * (pbar + 1e-12).log()).sum()
        return loss

    def predict(self, interaction):
        u, i = interaction[self.USER_ID], interaction[self.ITEM_ID]
        ua, ia = self.forward()
        return (ua[u] * ia[i]).sum(-1)

    def full_sort_predict(self, interaction):
        u = interaction[self.USER_ID]
        if self.restore_user_e is None:
            self.restore_user_e, self.restore_item_e = self.forward()
        return self.restore_user_e[u] @ self.restore_item_e.t()

    @torch.no_grad()
    def routing_report(self, users, items):
        ua, ia = self.forward()
        _, _, P = self._route(ua[users] * ia[items])
        counts = torch.bincount(P.argmax(-1), minlength=self.K)
        pbar = P.mean(0)
        entropy = -(pbar * (pbar + 1e-12).log()).sum()
        return counts.cpu().numpy(), float(entropy)
