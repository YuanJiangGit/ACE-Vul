"""Label-aligned counterfactual loss with disjoint physical node deletions."""
import torch
import torch.nn.functional as F

def vulnerability_logit(two_class_logits):
    """Binary pre-sigmoid logit is l_pos-l_neg, NOT l_pos alone (softmax CE)."""
    if two_class_logits.shape[-1] != 2:
        raise ValueError('Expected the two FILE-class logits, not evidence roles')
    return two_class_logits[..., 1] - two_class_logits[..., 0]

def select_disjoint_roles(role_probs, pool_mask, k=2):
    """One detached ordering, equal disjoint tails, evidence nodes only.

    For two-role softmax, log(p_sup)-log(p_con) equals the role-logit
    difference. With external Jev probabilities it is its log-odds analogue;
    this distinction must be recorded in the experiment manifest.
    """
    if role_probs.ndim != 2 or role_probs.shape[-1] != 2:
        raise ValueError('Final Jev variant expects [nodes, support/contradiction]')
    if k < 1:raise ValueError('k must be positive')
    ids=torch.nonzero(pool_mask.bool(),as_tuple=False).flatten()
    keff=min(k,len(ids)//2)
    if not keff:return ids[:0],ids[:0]
    p=role_probs.detach().index_select(0,ids)
    if not torch.isfinite(p).all() or (p<0).any():raise ValueError('Invalid probabilities')
    if not torch.allclose(p.sum(-1),torch.ones(len(ids),device=p.device,dtype=p.dtype),atol=1e-5):raise ValueError('Probabilities must sum to one')
    # Stable single ordering makes ties deterministic and tails disjoint.
    r=p[:,0].clamp_min(1e-12).log()-p[:,1].clamp_min(1e-12).log()
    order=ids.index_select(0,torch.argsort(r,stable=True))
    return order[-keff:],order[:keff]

def delete_encoded_nodes(node_features, adjacency, pool_mask, removed):
    """Physically delete nodes/edges, rather than zero adjacency and keep nodes.

    Called on ONE unpadded graph. Retained node attributes remain fixed, as in
    a node-deletion intervention. Returns kept IDs for aligning external roles.
    """
    if node_features.ndim!=3 or node_features.shape[0]!=1:raise ValueError('One graph required')
    n=node_features.shape[1]
    if adjacency.shape!=(1,n,n) or pool_mask.shape!=(1,n):raise ValueError('Graph shape mismatch')
    removed=removed.to(node_features.device,dtype=torch.long)
    if removed.numel() and (removed.min()<0 or removed.max()>=n):raise ValueError('Bad node ID')
    if removed.numel() and not pool_mask[0,removed].bool().all():raise ValueError('Cannot delete target/non-evidence node')
    keep_mask=torch.ones(n,device=node_features.device,dtype=torch.bool);keep_mask[removed]=False
    keep=torch.nonzero(keep_mask,as_tuple=False).flatten()
    return (node_features.index_select(1,keep),adjacency.index_select(1,keep).index_select(2,keep),pool_mask.index_select(1,keep),keep)

def final_counterfactual_loss(full_logits,no_support_logits,no_contradiction_logits,labels,margin=.5):
    """FINAL LOSS: exact aligned-margin + opposite-role zero-margin objective.

    L_cf = [m-s*(ell-ell_{-S^y})]_+ + [s*(ell-ell_{-S^not-y})]_+.
    Positive labels align with Support; negative labels with Contradiction.
    The caller must skip graphs with fewer than two pooled evidence nodes.
    Stage I supervised-only training does not call this function.
    """
    ell=vulnerability_logit(full_logits)
    ell_sup=vulnerability_logit(no_support_logits)
    ell_con=vulnerability_logit(no_contradiction_logits)
    labels=labels.to(device=ell.device,dtype=torch.long)
    if not ((labels==0)|(labels==1)).all():raise ValueError('Binary labels required')
    aligned=torch.where(labels.bool(),ell_sup,ell_con)
    opposite=torch.where(labels.bool(),ell_con,ell_sup)
    s=2*labels.to(ell.dtype)-1
    # Only the label-aligned intervention has a positive margin.
    return F.relu(margin-s*(ell-aligned))+F.relu(s*(ell-opposite))
