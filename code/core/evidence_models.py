"""
evidence_models.py - Agent-Assisted Contrastive Evidence Reasoning Framework

Overview
----
Implements the complete neural network model described in main_2.tex with the following components:

1. CodeEncoder (Section 3.1)
   - Encode target and evidence code using pretrained CodeBERT/GraphCodeBERT
   - Output representation vectors of dimension d_model

2. CandidateEvidenceGraph (Section 3.1)
   - Organize the candidate evidence returned by the agent into a graph G=(V, E)
   - Nodes: candidate evidence units with initial representations z_i^(0) = [Enc_code(e_i); phi_i]
   - Edges: typed relations such as call, data-flow, control-dep, same-file, and same-symbol

3. HypothesisConditionedReasoner (Section 3.2)
   - Derive the hypothesis-conditioned query from the target representation: h_q = MLP_q(h_x)
   - Use target-conditioned relational attention by default, as described in relational_gat.py
   - Use frozen Jev probabilities or learn them with the role head: (p_sup, p_con) = softmax(MLP_role(z_i))

4. ContrastiveEvidencePooler (Section 3.3)
   - Aggregate supporting and contradicting evidence separately:
     h_E^sup = sum(alpha_i^sup * z_i), alpha_i^sup = p_i^sup / (sum p_j^sup + eps)
     h_E^con = sum(alpha_i^con * z_i), alpha_i^con = p_i^con / (sum p_j^con + eps)

5. EvidenceAwareClassifier (Section 3.3)
   - Classifier input: h_cls = [h_x; h_E^sup; h_E^con; h_E^sup⊙h_E^con; h_x⊙(h_E^sup-h_E^con)]
   - Output: y_hat = sigma(MLP_cls(h_cls))

The following equations apply to the legacy GCN rather than the default R-GAT
-----------------------
Eq.3:  z_i^(0) = [Enc_code(e_i); phi_i]
Eq.4:  h_q = MLP_q(h_x)
Eq.5:  m_ij^(l) = MLP_m^(l)([z_i^(l); z_j^(l); h_q])
Eq.6:  bar_m_i^(l) = sum_{j in N(i)} m_ij^(l)
Eq.7:  z_i^(l+1) = MLP_u^(l)([z_i^(l); bar_m_i^(l); h_q])
Eq.8:  [l_sup, l_con] = MLP_role(z_i)
Eq.9:  [p_sup, p_con] = softmax(...)
Eq.10: alpha_i^sup = p_i^sup / (sum p_j^sup + eps)
Eq.11: h_E^sup = sum alpha_i^sup * z_i
Eq.12: h_cls = [h_x; h_E^sup; h_E^con; h_E^sup⊙h_E^con; h_x⊙(h_E^sup-h_E^con)]
Eq.13: y_hat = sigma(MLP_cls(h_cls))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class CodeEncoder(nn.Module):
    """
    Shared code encoder using pretrained CodeBERT / GraphCodeBERT.

    Args:
        model_name: HuggingFace model name
        d_model: Output dimension
        max_length: Maximum length in tokens
        freeze_layers: Freeze the first N Transformer layers
    """

    def __init__(self, model_name="microsoft/codebert-base", d_model=768,
                 max_length=512, freeze_layers=4):
        super().__init__()
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoModel, AutoTokenizer
        model_name = os.getenv("CODEBERT_PATH") or model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.d_model = d_model
        self.max_length = max_length

        for param in self.backbone.embeddings.parameters():
            param.requires_grad = False
        for i, layer in enumerate(self.backbone.encoder.layer):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        hidden = self.backbone.config.hidden_size
        self.proj = nn.Linear(hidden, d_model) if hidden != d_model else nn.Identity()

    def forward(self, code_texts: List[str]) -> torch.Tensor:
        """
        Args:
            code_texts: list of code strings
        Returns:
            (batch_size, d_model) CLS token representations
        """
        # Truncation strategy: Use the tokenizer's truncation parameter to keep the last max_length tokens
        # Note: The tokenizer truncates from the beginning by default. We need to truncate from the end
        inputs = self.tokenizer(
            code_texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        device = next(self.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.backbone(**inputs)
        return self.proj(outputs.last_hidden_state[:, 0, :])

    def encode_single(self, code_text: str) -> torch.Tensor:
        """Returns (d_model,)"""
        return self.forward([code_text]).squeeze(0)


class MLPSnippetEncoder(nn.Module):
    """Non-pretrained snippet encoder using CodeBERT tokenization.

    Tokens are mapped through randomly initialized trainable embeddings,
    pooled over non-padding positions, and projected to ``d_model`` by a
    two-layer MLP. Target and evidence snippets share this module.
    """

    def __init__(
        self,
        tokenizer_name="microsoft/codebert-base",
        d_model=768,
        max_length=512,
        embedding_dim=256,
        hidden_dim=512,
        dropout=0.1,
        layer_norm=False,
    ):
        super().__init__()
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoTokenizer

        tokenizer_name = os.getenv("CODEBERT_PATH") or tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        padding_idx = self.tokenizer.pad_token_id
        self.embedding = nn.Embedding(
            len(self.tokenizer), embedding_dim, padding_idx=padding_idx
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        if padding_idx is not None:
            nn.init.zeros_(self.embedding.weight[padding_idx])
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.pool_norm = nn.LayerNorm(embedding_dim) if layer_norm else nn.Identity()
        self.output_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.d_model = d_model
        self.max_length = max_length

    def forward(self, code_texts: List[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            code_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = self.embedding.weight.device
        input_ids = inputs["input_ids"].to(device)
        mask = inputs["attention_mask"].to(device=device, dtype=self.embedding.weight.dtype)
        token_features = self.embedding(input_ids)
        pooled = (token_features * mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.output_norm(self.mlp(self.pool_norm(pooled)))

    def encode_single(self, code_text: str) -> torch.Tensor:
        """Returns (d_model,)"""
        return self.forward([code_text]).squeeze(0)


class HypothesisConditionedReasoner(nn.Module):
    """
    Hypothesis-conditioned contrastive evidence reasoner (Section 3.2).

    Includes:
    - Query projection: h_q = MLP_q(h_x)
    - L layers of conditional message passing
    - Two-role prediction head: MLP_role -> (p_sup, p_con)

    Args:
        d_model: Node representation dimension
        d_struct: Structural feature dimension
        n_layers: Number of GNN message-passing layers
        hidden_dim: MLP hidden layer dimension
        graph_reasoner: gcn uses legacy conditional message passing with sum aggregation. rgat uses relational attention.
            The public training entry points use rgat by default.
    """

    def __init__(self, d_model=768, d_struct=12, n_layers=2, hidden_dim=768, num_roles=2,
                 graph_reasoner=None):
        super().__init__()
        if num_roles < 2:
            raise ValueError("num_roles must be at least 2")
        self.d_model = d_model
        self.d_struct = d_struct
        self.n_layers = n_layers
        self.graph_reasoner = graph_reasoner or 'rgat'
        if self.graph_reasoner not in ('gcn', 'rgat'):
            raise ValueError('graph_reasoner must be gcn or rgat')
        self.num_roles = num_roles

        self.query_proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
        )

        self.message_mlps = nn.ModuleList()
        self.update_mlps = nn.ModuleList()
        if self.graph_reasoner == 'rgat':
            from graph_builder import EDGE_TYPES
            from relational_gat import RelationalGraphAttention
            self.rgat_layers = nn.ModuleList([
                # RelationalGraphAttention(d_model, hidden_dim, 1 + len(EDGE_TYPES))
                RelationalGraphAttention(d_model, hidden_dim, 1 + 5)
                for _ in range(n_layers)
            ])
        for _ in range(n_layers):
            if self.graph_reasoner == 'gcn':
                self.message_mlps.append(nn.Sequential(
                    nn.Linear(2 * d_model + d_model, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, d_model),
                ))
            self.update_mlps.append(nn.Sequential(
                nn.Linear(2 * d_model + d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, d_model),
            ))

        self.role_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_roles),
        )

    def forward(
        self,
        h_x: torch.Tensor,
        node_features: torch.Tensor,
        adj_matrix: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform conditional graph reasoning and return probabilities for both roles.

        Args:
            h_x: (batch, d_model) Target code representation
            node_features: (batch, n_nodes, d_model) Initial node representations
            adj_matrix: (batch, n_nodes, n_nodes). GCN accepts a binary matrix or None.
                R-GAT requires relation bitsets because a binary matrix cannot recover discarded relation types.

        Returns:
            role_probs: (batch, n_nodes, 2) Probabilities for both roles [p_sup, p_con]
            final_nodes: (batch, n_nodes, d_model) Final node representations z_i
        """
        batch_size, n_nodes, d = node_features.shape
        h_q = self.query_proj(h_x)

        z = node_features
        for layer_idx in range(self.n_layers):
            h_q_expanded = h_q.unsqueeze(1).expand(-1, n_nodes, -1)

            if self.graph_reasoner == 'rgat':
                agg_messages = self.rgat_layers[layer_idx](z, h_q, adj_matrix)
                update_input = torch.cat([z, agg_messages, h_q_expanded], dim=-1)
                z = self.update_mlps[layer_idx](update_input)
                continue

            z_i = z.unsqueeze(2).expand(-1, -1, n_nodes, -1)
            z_j = z.unsqueeze(1).expand(-1, n_nodes, -1, -1)
            h_q_pair = h_q_expanded.unsqueeze(2).expand(-1, -1, n_nodes, -1)

            pair_input = torch.cat([z_i, z_j, h_q_pair], dim=-1)
            messages = self.message_mlps[layer_idx](pair_input)

            if adj_matrix is not None:
                mask = adj_matrix.unsqueeze(-1)
                messages = messages * mask
            else:
                pass

            agg_messages = messages.sum(dim=2)

            update_input = torch.cat([z, agg_messages, h_q_expanded], dim=-1)
            z = self.update_mlps[layer_idx](update_input)

        role_logits = self.role_head(z)
        role_probs = F.softmax(role_logits, dim=-1)

        return role_probs, z


class ContrastiveEvidencePooler(nn.Module):
    """
    Contrastive evidence pooler (Section 3.3).

    Aggregate supporting and contradicting evidence separately:
      alpha_i^sup = p_i^sup / (sum p_j^sup + eps)
      h_E^sup = sum alpha_i^sup * z_i
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        node_features: torch.Tensor,
        role_probs: torch.Tensor,
        pool_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (batch, n_nodes, d_model)
            role_probs: (batch, n_nodes, 2) [p_sup, p_con]
            pool_mask: optional (batch, n_nodes) bool/float mask; True keeps a
                node eligible for evidence pooling. Target nodes should be False.

        Returns:
            h_sup: (batch, d_model) Supporting evidence representation
            h_con: (batch, d_model) Contradicting evidence representation
        """
        p_sup = role_probs[:, :, 0]
        p_con = role_probs[:, :, 1]
        if pool_mask is not None:
            pool_mask = pool_mask.to(device=p_sup.device, dtype=p_sup.dtype)
            p_sup = p_sup * pool_mask
            p_con = p_con * pool_mask

        alpha_sup = p_sup / (p_sup.sum(dim=-1, keepdim=True) + self.eps)
        alpha_con = p_con / (p_con.sum(dim=-1, keepdim=True) + self.eps)

        h_sup = (alpha_sup.unsqueeze(-1) * node_features).sum(dim=1)
        h_con = (alpha_con.unsqueeze(-1) * node_features).sum(dim=1)

        return h_sup, h_con


class EvidenceAwareClassifier(nn.Module):
    """
    Evidence-aware classifier (Section 3.3).

    Input: h_cls = [h_x; h_E^sup; h_E^con; h_E^sup⊙h_E^con; h_x⊙(h_E^sup-h_E^con)]
    Output: y_hat = sigma(MLP_cls(h_cls))

    Args:
        d_model: Representation dimension
        hidden_dim: MLP hidden layer dimension
    """

    def __init__(self, d_model=768, hidden_dim=512, use_evidence: bool = True):
        super().__init__()
        self.use_evidence = use_evidence
        input_dim = 5 * d_model if use_evidence else d_model
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.constant_(self.mlp[-1].bias, -0.5)

    def forward(self, h_x, h_sup, h_con):
        """Return probability y_hat in (0, 1)."""
        if self.use_evidence:
            h_cls = torch.cat([
                h_x, h_sup, h_con,
                h_sup * h_con,
                h_x * (h_sup - h_con),
            ], dim=-1)
        else:
            h_cls = h_x
        return torch.sigmoid(self.mlp(h_cls).squeeze(-1))


def load_rgat_checkpoint(path):
    """Read bare epoch weights and wrapped best checkpoints before building the model."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    projection = state.get("reasoner.rgat_layers.0.weight")
    if projection is None or projection.ndim != 3:
        raise ValueError(f"{path}: missing R-GAT projection [relations, model, hidden]")
    hidden = projection.shape[-1]
    query = state.get("reasoner.query_proj.0.weight")
    if query is None or query.ndim != 2 or query.shape[0] != hidden:
        raise ValueError(f"{path}: inconsistent R-GAT and query projection dimensions")
    return state, hidden


class ContrastiveEvidenceModel(nn.Module):
    """
    Complete Agent-Assisted Contrastive Evidence Reasoning model.

    Combines CodeEncoder + HypothesisConditionedReasoner +
    ContrastiveEvidencePooler + EvidenceAwareClassifier。

    Args:
        encoder_name: Pretrained encoder name
        d_model: Representation dimension
        d_struct: Structural feature dimension
        gnn_layers: Number of GNN layers
        gnn_hidden: GNN hidden dimension
        cls_hidden: Classifier hidden dimension
        freeze_encoder_layers: Number of encoder layers to freeze
        max_code_length: Maximum code length in tokens
    """

    def __init__(
        self,
        encoder_name="microsoft/codebert-base",
        encoder_kind="codebert",
        d_model=768,
        d_struct=0,
        gnn_layers=2,
        gnn_hidden=768,
        cls_hidden=512,
        freeze_encoder_layers=4,
        max_code_length=512,
        use_evidence: bool = True,
        mlp_embedding_dim=256,
        mlp_hidden_dim=512,
        mlp_dropout=0.1,
        mlp_layer_norm=False,
        num_roles=2,
        graph_reasoner: Optional[str] = None,
    ):
        super().__init__()
        if encoder_kind == "codebert":
            self.encoder = CodeEncoder(
                model_name=encoder_name, d_model=d_model,
                max_length=max_code_length, freeze_layers=freeze_encoder_layers,
            )
        elif encoder_kind == "mlp":
            self.encoder = MLPSnippetEncoder(
                tokenizer_name=encoder_name,
                d_model=d_model,
                max_length=max_code_length,
                embedding_dim=mlp_embedding_dim,
                hidden_dim=mlp_hidden_dim,
                dropout=mlp_dropout,
                layer_norm=mlp_layer_norm,
            )
        else:
            raise ValueError(f"unsupported encoder_kind: {encoder_kind}")
        if d_struct > 0:
            self.struct_proj = nn.Linear(d_model + d_struct, d_model)
            nn.init.xavier_uniform_(self.struct_proj.weight, gain=0.1)
            nn.init.zeros_(self.struct_proj.bias)
        else:
            self.struct_proj = nn.Identity()
        self.reasoner = HypothesisConditionedReasoner(
            d_model=d_model, d_struct=d_struct,
            n_layers=gnn_layers, hidden_dim=gnn_hidden, num_roles=num_roles,
            graph_reasoner=graph_reasoner,
        )
        self.pooler = ContrastiveEvidencePooler()
        self.classifier = EvidenceAwareClassifier(
            d_model=d_model, hidden_dim=cls_hidden, use_evidence=use_evidence,
        )
        self.d_model = d_model
        self.d_struct = d_struct
        self.encoder_kind = encoder_kind
        self.gnn_hidden = gnn_hidden
        self.num_roles = num_roles

    def forward(
        self,
        target_code: str,
        evidence_snippets: List[str],
        struct_features: Optional[torch.Tensor] = None,
        adj_matrix: Optional[torch.Tensor] = None,
        pool_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Run a forward pass for a single sample.

        Args:
            target_code: Target code string
            evidence_snippets: List of candidate evidence code snippets
            struct_features: (1, n_evidence, d_struct) Structural features
            adj_matrix: (1, n_evidence, n_evidence) Adjacency matrix

        Returns:
            dict: y_hat, role_probs, h_sup, h_con, h_x, node_features
        """
        h_x = self.encoder.encode_single(target_code).unsqueeze(0)

        if not evidence_snippets:
            evidence_snippets = ["/* no evidence */"]

        h_ev = self.encoder(evidence_snippets).unsqueeze(0)
        n_ev = h_ev.shape[1]

        if self.d_struct > 0:
            if struct_features is None:
                struct_features = torch.zeros(1, n_ev, self.d_struct, device=h_x.device)

            struct_features = struct_features.to(h_ev.device)
            if struct_features.dim() == 2:
                struct_features = struct_features.unsqueeze(0)
            if struct_features.shape[1] < n_ev:
                pad = torch.zeros(1, n_ev - struct_features.shape[1], self.d_struct, device=h_ev.device)
                struct_features = torch.cat([struct_features, pad], dim=1)

            combined = torch.cat([h_ev, struct_features[:, :n_ev, :]], dim=-1)
            node_features = self.struct_proj(combined)
        else:
            node_features = self.struct_proj(h_ev)

        role_probs, updated_nodes = self.reasoner(h_x, node_features, adj_matrix)
        if pool_mask is not None and pool_mask.dim() == 1:
            pool_mask = pool_mask.unsqueeze(0)
        h_sup, h_con = self.pooler(updated_nodes, role_probs, pool_mask)
        y_hat = self.classifier(h_x, h_sup, h_con)

        return {
            "y_hat": y_hat.squeeze(0),
            "role_probs": role_probs.squeeze(0),
            "h_sup": h_sup.squeeze(0),
            "h_con": h_con.squeeze(0),
            "h_x": h_x.squeeze(0),
            "node_features": node_features.squeeze(0),
        }

    def forward_batch(
        self,
        target_codes: List[str],
        all_evidence_snippets: List[List[str]],
        all_struct_features: Optional[List[torch.Tensor]] = None,
        all_adj_matrices: Optional[List[torch.Tensor]] = None,
        all_pool_masks: Optional[List[torch.Tensor]] = None,
        external_roles: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Run a batched forward pass.

        Args:
            target_codes: List of target code strings
            all_evidence_snippets: List of candidate evidence items for each sample
            all_struct_features: Structural features for each sample
            all_adj_matrices: Adjacency matrix for each sample

        Returns:
            dict: y_hat, role_probs, h_sup, h_con, h_x, node_features
        """
        batch_size = len(target_codes)
        max_n_ev = max(len(ev) for ev in all_evidence_snippets)
        max_n_ev = max(max_n_ev, 1)
        device = next(self.parameters()).device

        h_x = self.encoder(target_codes)

        flat_evidence = []
        evidence_counts = []
        for ev in all_evidence_snippets:
            evidence_counts.append(len(ev))
            flat_evidence.extend(ev)

        if flat_evidence:
            flat_h_ev = self.encoder(flat_evidence)
        else:
            flat_h_ev = torch.zeros(0, self.d_model, device=device)

        h_ev = torch.zeros(batch_size, max_n_ev, self.d_model, device=device)
        offset = 0
        mask_list = []
        sf_list = []

        for i in range(batch_size):
            n_ev = evidence_counts[i]
            if n_ev > 0:
                h_ev[i, :n_ev, :] = flat_h_ev[offset:offset + n_ev]
                offset += n_ev

            if self.d_struct > 0:
                if all_struct_features and i < len(all_struct_features):
                    sf = all_struct_features[i].to(device=device)
                else:
                    sf = torch.zeros(n_ev, self.d_struct, device=device)
                if sf.shape[0] < max_n_ev:
                    sf = torch.cat([sf, torch.zeros(max_n_ev - sf.shape[0], self.d_struct, device=sf.device)], dim=0)
                sf_list.append(sf)

            if all_pool_masks and i < len(all_pool_masks):
                mask = all_pool_masks[i].to(device=device, dtype=torch.bool)
            else:
                mask = torch.ones(n_ev, dtype=torch.bool, device=device)
            if mask.shape[0] < max_n_ev:
                mask = torch.cat([mask, torch.zeros(max_n_ev - mask.shape[0], dtype=torch.bool, device=mask.device)], dim=0)
            mask_list.append(mask)

        pool_mask = torch.stack(mask_list)

        if self.d_struct > 0:
            struct_features = torch.stack(sf_list).to(device)
            combined = torch.cat([h_ev, struct_features], dim=-1)
            node_features = self.struct_proj(combined)
        else:
            node_features = self.struct_proj(h_ev)

        adj_matrix = None
        if all_adj_matrices:
            adj_list = []
            for i, adj in enumerate(all_adj_matrices):
                adj = adj.to(device=device)
                n = adj.shape[0]
                if n < max_n_ev:
                    pad = torch.zeros(max_n_ev, max_n_ev, device=device, dtype=adj.dtype)
                    pad[:n, :n] = adj
                    adj = pad
                adj_list.append(adj)
            adj_matrix = torch.stack(adj_list)

        result = self.forward_from_encoded(
            h_x=h_x,
            node_features=node_features,
            adj_matrix=adj_matrix,
            pool_mask=pool_mask,
            external_roles=external_roles,
        )

        return {
            "y_hat": result["y_hat"],
            "role_probs": result["role_probs"],
            "h_sup": result["h_sup"],
            "h_con": result["h_con"],
            "h_x": h_x,
            "initial_node_features": node_features,
            "node_features": result["node_features"],
            "adj_matrix": adj_matrix,
            "pool_mask": pool_mask,
        }

    def forward_from_encoded(
        self,
        h_x: torch.Tensor,
        node_features: torch.Tensor,
        adj_matrix: Optional[torch.Tensor] = None,
        pool_mask: Optional[torch.Tensor] = None,
        external_roles: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run graph reasoning/classification from precomputed encodings.

        Stage II evaluates multiple counterfactual masks over the same target
        and evidence texts. Reusing CodeBERT outputs avoids constructing many
        duplicate encoder graphs inside one optimizer step.
        """
        role_probs, updated_nodes = self.reasoner(h_x, node_features, adj_matrix)
        if external_roles is not None:
            if external_roles.shape != role_probs.shape:
                raise ValueError("Jev probabilities do not match graph dimensions")
            role_probs = external_roles.to(role_probs)
        h_sup, h_con = self.pooler(updated_nodes, role_probs, pool_mask)
        y_hat = self.classifier(h_x, h_sup, h_con)
        return {
            "y_hat": y_hat,
            "role_probs": role_probs,
            "h_sup": h_sup,
            "h_con": h_con,
            "node_features": updated_nodes,
        }


def compute_structural_features(
    evidence_nodes: List,
    target_code: str,
    graph_distances: Optional[List[int]] = None,
) -> torch.Tensor:
    """
    Extract structural features φ_i from candidate evidence nodes (Section 3.1).

    Features (dim=12):
      0: node_type encoding (normalized to [0,1])
      1: source encoding (0=static, 1=agent)
      2: graph_distance (normalized)
      3: span_length (log normalized)
      4: has_valid_span (binary)
      5: confidence / 100
      6: contains control flow keywords
      7: contains function call
      8: contains comparison operators
      9: contains return/error handling
      10: token overlap with target (Jaccard)
      11: is_target (binary)
    """
    TYPE_MAP = {
        "target": 0.0, "call-site": 1.0, "callee-summary": 2.0,
        "assignment": 3.0, "condition": 4.0, "return": 5.0,
        "macro": 6.0, "comment": 7.0, "other": 8.0,
    }

    n = len(evidence_nodes)
    features = torch.zeros(n, 12)
    target_tokens = set(target_code.lower().split())

    if graph_distances is None:
        graph_distances = [-1] * n
    max_dist = max((d for d in graph_distances if d >= 0), default=1)
    max_dist = max(max_dist, 1)

    for i, node in enumerate(evidence_nodes):
        if hasattr(node, 'node_type'):
            features[i, 0] = TYPE_MAP.get(node.node_type, 8.0) / 8.0
            features[i, 1] = 1.0 if node.source == "agent" else 0.0
            features[i, 5] = node.confidence / 100.0
            code = node.text
        else:
            ev_type = node.get("node_type", node.get("evidence_type", "other"))
            features[i, 0] = TYPE_MAP.get(ev_type, 8.0) / 8.0
            features[i, 1] = 1.0 if node.get("source") == "agent" else 0.0
            features[i, 5] = node.get("confidence", node.get("relevance_score", 50)) / 100.0
            code = node.get("text", node.get("code_snippet", ""))

        g_dist = graph_distances[i] if i < len(graph_distances) else -1
        features[i, 2] = (g_dist if g_dist >= 0 else max_dist + 1) / (max_dist + 1)

        span_len = 0
        if hasattr(node, 'span_start'):
            span_len = max(0, (node.span_end or 0) - (node.span_start or 0))
        features[i, 3] = min(np.log1p(span_len) / 10.0, 1.0)
        features[i, 4] = 1.0 if span_len > 0 else 0.0

        code_lower = code.lower()
        features[i, 6] = 1.0 if any(kw in code_lower for kw in ['if ', 'switch ', 'else', 'for ', 'while ']) else 0.0
        features[i, 7] = 1.0 if '(' in code and ')' in code else 0.0
        features[i, 8] = 1.0 if any(op in code for op in ['<', '>', '<=', '>=', '==', '!=']) else 0.0
        features[i, 9] = 1.0 if any(kw in code_lower for kw in ['return ', 'throw', 'error', 'exception']) else 0.0

        ev_tokens = set(code.lower().split())
        if target_tokens and ev_tokens:
            features[i, 10] = len(target_tokens & ev_tokens) / len(target_tokens | ev_tokens)

        if hasattr(node, 'node_id'):
            features[i, 11] = 1.0 if node.node_id == "target" else 0.0
        else:
            features[i, 11] = 1.0 if node.get("node_id") == "target" else 0.0

    return features
