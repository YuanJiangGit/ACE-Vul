"""Query-conditioned relational graph attention for the existing evidence graph.

Adjacency uses a lossless bit set: bit 0 is the existing self-loop, subsequent
bits follow graph_builder.EDGE_TYPES. Multiple relations on one pair coexist.
The [B,N,N] representation deliberately preserves physical node-deletion APIs.
"""
import torch
from torch import nn
from torch.nn import functional as F


class RelationalGraphAttention(nn.Module):
    """Single-head, across-relation GAT; no additional tunable head count.

For each receiver i, normalize scores jointly over present (neighbor j,
relation r) pairs. Relation-specific projections/attention distinguish edge
semantics. The original hypothesis query conditions relation scores.
"""

    def __init__(self, d_model, hidden_dim, n_relations):
        super().__init__()
        self.n_relations = n_relations
        self.weight = nn.Parameter(torch.empty(n_relations, d_model, hidden_dim))
        self.attn_source = nn.Parameter(torch.empty(n_relations, hidden_dim))
        self.attn_target = nn.Parameter(torch.empty(n_relations, hidden_dim))
        self.attn_query = nn.Parameter(torch.empty(n_relations, d_model))
        for relation in self.weight:
            nn.init.xavier_uniform_(relation)
        for parameter in (self.attn_source, self.attn_target, self.attn_query):
            nn.init.xavier_uniform_(parameter)

    def forward(self, nodes, query, adjacency, return_attention=False):
        if adjacency is None:
            raise ValueError('R-GAT requires typed adjacency, not an implicit complete graph')
        b, n, _ = nodes.shape
        if adjacency.shape != (b, n, n):
            raise ValueError('Expected typed adjacency [batch,nodes,nodes]')
        if not torch.isfinite(adjacency).all() or (adjacency < 0).any():
            raise ValueError('Invalid typed adjacency')
        bits = adjacency.long()
        if not torch.equal(bits.to(adjacency.dtype), adjacency):
            raise ValueError('Typed adjacency must contain integer relation bit sets')
        if (bits >= (1 << self.n_relations)).any():
            raise ValueError('Unknown relation bit')
        eye = torch.eye(n, dtype=torch.bool, device=nodes.device)[None]
        if (((bits & 1) != 0) & ~eye).any():
            raise ValueError('Binary adjacency is not typed adjacency; use relation_aware=True')
        relation_bits = 1 << torch.arange(self.n_relations, device=nodes.device)
        # Stored adjacency is [batch, sender, receiver].
        bits_by_receiver = bits.transpose(-1, -2)
        mask = (bits_by_receiver[..., None] & relation_bits) != 0
        # mask is [batch, receiver, sender, relation].
        projected = torch.einsum('bnd,rdh->bnrh', nodes, self.weight)
        source = torch.einsum('bnrh,rh->bnr', projected, self.attn_source)
        target = torch.einsum('bnrh,rh->bnr', projected, self.attn_target)
        conditioned = torch.einsum('bd,rd->br', query, self.attn_query)
        scores = F.leaky_relu(target[:, :, None, :] + source[:, None, :, :]
                              + conditioned[:, None, None, :], negative_slope=.2)
        flat_mask = mask.flatten(2)
        flat_scores = scores.flatten(2).masked_fill(~flat_mask, float('-inf'))
        # A padded/isolated receiver has no valid incoming relation. Return zero
        # attention, not a uniform distribution over masked nodes (or NaNs).
        flat_scores = flat_scores.masked_fill(~flat_mask.any(dim=-1, keepdim=True), 0.0)
        attention = flat_scores.softmax(dim=-1).masked_fill(~flat_mask, 0.0).reshape_as(scores)
        aggregated = torch.einsum('bijr,bjrh->bih', attention, projected)
        result = F.relu(aggregated)
        if return_attention:
            return result, attention
        return result
