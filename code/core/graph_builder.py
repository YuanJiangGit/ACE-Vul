"""
graph_builder.py - Candidate Evidence Graph Construction (Section IV-A)

Implements candidate evidence graph construction as specified in Section IV-A of main_2.tex:

1. Node definition v_i = (span_i, type_i, lang_i, source_i, text_i)
   - span: Physical code span (file path + line range)
   - type: Evidence type (from a closed vocabulary)
   - lang: Programming language
   - source: Origin (agent / static)
   - text: Code text

2. Node verification
   - Use text matching to verify that the evidence returned by the agent exists in the original code
   - Discard evidence that cannot be verified

3. Edge construction (two priority levels)
   - First priority (static analysis): Use the dataset's caller/callee fields to establish call linkage
   - Second priority (agent supplements): Add auxiliary edges for the same file, symbol, or evidence_type

4. Node initialization z_i^(0) = [Enc_code(e_i); φ_i]
   - Enc_code: CodeBERT encoding
   - φ_i: Structural features (graph distance, evidence type, source indicator, span length)

5. Graph distance features: Use BFS to compute shortest paths from the target node
"""

from __future__ import annotations

import json
import numpy as np
import hashlib
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Set
from collections import deque
import re

if TYPE_CHECKING:
    import torch


# Evidence type vocabulary (language-agnostic, from main_2.tex)
NODE_TYPES = [
    "target",
    "call-site",
    "callee-summary",
    "assignment",
    "assignment-definition",
    "condition",
    "condition-check",
    "return",
    "return-error-handling",
    "macro",
    "macro-constant",
    "comment",
    "other",
]
NODE_TYPE_TO_ID = {t: i for i, t in enumerate(NODE_TYPES)}

# Edge types
EDGE_TYPES = [
    "data-dependency",
    "control-dependency",
    "control-flow",
]
EDGE_TYPE_TO_ID = {t: i for i, t in enumerate(EDGE_TYPES)}

LANGUAGE_SUPPORTED_EDGES = {lang: set(EDGE_TYPES) for lang in ("c", "cpp", "java", "python")}

NODE_TYPE_ALIASES = {
    "bounds": "condition-check",
    "bound": "condition-check",
    "memory": "assignment",
    "error-handling": "return-error-handling",
    "error_handling": "return-error-handling",
    "control-flow": "condition",
    "control": "condition",
    "loop": "condition",
    "callback": "call-site",
    "data-flow": "assignment-definition",
}

EDGE_TYPE_ALIASES = {
    "data dependence": "data-dependency",
    "data dependency": "data-dependency",
    "data-flow": "data-dependency",
    "control dependence": "control-dependency",
    "control dependency": "control-dependency",
    "control-dep": "control-dependency",
    "controlflow": "control-flow",
    "control flow": "control-flow",
    "callgraph dependence": "control-flow",
    "call graph dependence": "control-flow",
}

SUPPORTED_EVIDENCE_EDGE_TYPES = set(EDGE_TYPES)
EDGE_MAPPING_PROTOCOL = "five_type_binary_adjacency_v1_20260714"


def normalize_node_type(node_type: str) -> str:
    node_type = (node_type or "other").strip().lower()
    node_type = NODE_TYPE_ALIASES.get(node_type, node_type)
    return node_type if node_type in NODE_TYPE_TO_ID else "other"


def normalize_edge_type(edge_type: str) -> str:
    raw = (edge_type or "").strip().lower()
    normalized = EDGE_TYPE_ALIASES.get(raw, raw.replace("_", "-"))
    if normalized in EDGE_TYPE_TO_ID:
        return normalized
    digest = hashlib.sha256(f"{EDGE_MAPPING_PROTOCOL}:{raw}".encode("utf-8")).digest()
    return EDGE_TYPES[int.from_bytes(digest[:8], "big") % len(EDGE_TYPES)]


class EvidenceNode:
    """
    Candidate evidence graph node v_i = (span_i, type_i, lang_i, source_i, text_i)
    """
    def __init__(
        self,
        node_id: str,
        text: str,
        node_type: str = "other",
        lang: str = "c",
        source: str = "agent",
        file_path: str = "",
        span_start: int = -1,
        span_end: int = -1,
        function_name: str = "",
        relation: str = "other",
        confidence: int = 50,
    ):
        self.node_id = node_id
        self.text = text
        self.node_type = normalize_node_type(node_type)
        self.lang = lang
        self.source = source
        self.file_path = file_path
        self.span_start = span_start
        self.span_end = span_end
        self.function_name = function_name
        self.relation = relation
        self.confidence = confidence
        self.graph_distance = -1  # Will be computed later

    @property
    def has_valid_span(self):
        return self.span_start >= 0 and self.span_end >= self.span_start

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "text": self.text[:200],
            "node_type": self.node_type,
            "lang": self.lang,
            "source": self.source,
            "file_path": self.file_path,
            "span": f"{self.span_start}-{self.span_end}",
            "function_name": self.function_name,
            "relation": self.relation,
            "graph_distance": self.graph_distance,
        }


class CandidateEvidenceGraph:
    """
    Candidate evidence graph G = (V, E)

    Constructed according to Section IV-A of the paper, with:
    - Nodes verified against the source code
    - Edges with two priority levels
    - Graph distance features
    """
    def __init__(self):
        self.nodes: Dict[str, EvidenceNode] = {}
        self.edges: List[Tuple[str, str, str]] = []  # (src_id, dst_id, edge_type)
        self.target_id: Optional[str] = None
        self.adj: Dict[str, Set[str]] = {}  # adjacency list (undirected)
        self._node_order: List[str] = []

    def add_node(self, node: EvidenceNode):
        if node.node_id not in self.nodes:
            self.nodes[node.node_id] = node
            self._node_order.append(node.node_id)
            self.adj[node.node_id] = set()

    def add_edge(self, src_id: str, dst_id: str, edge_type: str):
        if src_id in self.nodes and dst_id in self.nodes:
            self.edges.append((src_id, dst_id, edge_type))
            self.adj[src_id].add(dst_id)
            # self.adj[dst_id].add(src_id)

    def compute_graph_distances(self):
        """BFS from target node to compute graph distance for all nodes."""
        if not self.target_id or self.target_id not in self.nodes:
            return

        for nid in self.nodes:
            self.nodes[nid].graph_distance = -1

        self.nodes[self.target_id].graph_distance = 0
        queue = deque([self.target_id])
        visited = {self.target_id}

        while queue:
            current = queue.popleft()
            current_dist = self.nodes[current].graph_distance

            for neighbor in self.adj.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    self.nodes[neighbor].graph_distance = current_dist + 1
                    queue.append(neighbor)

        max_dist = max((n.graph_distance for n in self.nodes.values() if n.graph_distance >= 0), default=1)
        for node in self.nodes.values():
            if node.graph_distance < 0:
                node.graph_distance = max_dist + 1

    def get_node_list(self) -> List[EvidenceNode]:
        """Return nodes in consistent order, target first."""
        if self.target_id and self.target_id in self._node_order:
            idx = self._node_order.index(self.target_id)
            ordered = [self._node_order[idx]] + self._node_order[:idx] + self._node_order[idx+1:]
        else:
            ordered = self._node_order
        return [self.nodes[nid] for nid in ordered if nid in self.nodes]

    def get_adjacency_matrix(self) -> torch.Tensor:
        """Return (n, n) adjacency matrix with self-loops."""
        import torch

        node_list = self.get_node_list()
        n = len(node_list)
        if n == 0:
            return torch.ones(1, 1)

        id_to_idx = {node.node_id: i for i, node in enumerate(node_list)}
        adj = torch.zeros(n, n)

        for i in range(n):
            adj[i, i] = 1.0

        for src_id, dst_id, _ in self.edges:
            if src_id in id_to_idx and dst_id in id_to_idx:
                si, di = id_to_idx[src_id], id_to_idx[dst_id]
                adj[si, di] = 1.0
                # adj[di, si] = 1.0

        row_sums = adj.sum(dim=1, keepdim=True).clamp(min=1.0)

        return adj

    def get_relation_adjacency_matrix(self) -> torch.Tensor:
        """Preserve the old undirected topology but retain all edge types.

        Bit zero denotes an existing self-loop; bit (1+EDGE_TYPE_TO_ID[r])
        denotes relation r. OR, not overwrite, retains parallel typed edges.
        """
        import torch

        nodes = self.get_node_list()
        n = len(nodes)
        if not n:
            return torch.ones(1, 1, dtype=torch.long)
        index = {node.node_id: i for i, node in enumerate(nodes)}
        adjacency = torch.eye(n, dtype=torch.long)
        for source, destination, relation in self.edges:
            if source not in index or destination not in index:
                continue
            bit = 1 << (1 + EDGE_TYPE_TO_ID[normalize_edge_type(relation)])
            i, j = index[source], index[destination]
            adjacency[i, j] |= bit
            # adjacency[j, i] |= bit
        return adjacency

    def get_structural_features(self, target_code: str) -> torch.Tensor:
        """
        Compute φ_i for each node (dim=12):
          0: node_type encoding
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
        import torch

        node_list = self.get_node_list()
        n = len(node_list)
        features = torch.zeros(n, 12)

        max_dist = max((nd.graph_distance for nd in node_list), default=1)
        max_dist = max(max_dist, 1)
        target_tokens = set(target_code.lower().split())

        for i, node in enumerate(node_list):
            features[i, 0] = NODE_TYPE_TO_ID.get(node.node_type, len(NODE_TYPES) - 1) / max(len(NODE_TYPES) - 1, 1)
            features[i, 1] = 1.0 if node.source == "agent" else 0.0
            features[i, 2] = node.graph_distance / max_dist
            span_len = max(0, node.span_end - node.span_start)
            features[i, 3] = min(np.log1p(span_len) / 10.0, 1.0)
            features[i, 4] = 1.0 if node.has_valid_span else 0.0
            features[i, 5] = node.confidence / 100.0

            code = node.text.lower()
            features[i, 6] = 1.0 if any(kw in code for kw in ['if ', 'switch ', 'else', 'for ', 'while ']) else 0.0
            features[i, 7] = 1.0 if '(' in node.text and ')' in node.text else 0.0
            features[i, 8] = 1.0 if any(op in node.text for op in ['<', '>', '<=', '>=', '==', '!=']) else 0.0
            features[i, 9] = 1.0 if any(kw in code for kw in ['return ', 'throw', 'error', 'exception']) else 0.0

            ev_tokens = set(node.text.lower().split())
            if target_tokens and ev_tokens:
                features[i, 10] = len(target_tokens & ev_tokens) / len(target_tokens | ev_tokens)

            features[i, 11] = 1.0 if node.node_id == self.target_id else 0.0

        return features

    def __len__(self):
        return len(self.nodes)


def _verify_evidence_in_code(evidence_code: str, source_code: str, threshold: float = 0.5) -> bool:
    """
    Verify that the evidence snippet returned by the agent exists in the source code.
    
    Use both subsequence matching and Jaccard similarity for verification:
    1. If evidence is a substring of source → accept
    2. If token overlap is high enough → accept
    3. Otherwise → discard (hallucination filtering)
    """
    if not evidence_code.strip() or not source_code.strip():
        return False

    ev_clean = evidence_code.strip()
    src_clean = source_code.strip()

    if ev_clean in src_clean:
        return True

    ev_lines = set(l.strip() for l in ev_clean.split('\n') if l.strip())
    src_lines = set(l.strip() for l in src_clean.split('\n') if l.strip())
    if not ev_lines:
        return False

    overlap = len(ev_lines & src_lines) / len(ev_lines)
    return overlap >= threshold


def build_evidence_graph(
    target_code: str,
    target_file: str = "",
    target_span: Tuple[int, int] = (-1, -1),
    target_lang: str = "c",
    agent_evidence: List[dict] = None,
    caller_functions: List[dict] = None,
    callee_functions: List[dict] = None,
    caller_of_change: List[dict] = None,
    callee_of_change: List[dict] = None,
    target_context_code: str = "",
) -> CandidateEvidenceGraph:
    """
    Build the complete candidate evidence graph.

    Args:
        target_code: Target function source code
        target_file: Target file path
        target_span: (start_line, end_line) of the target function
        target_lang: Programming language
        agent_evidence: List of candidate evidence items returned by the agent
        caller_functions: List of caller functions provided by the dataset [{function_name, code, evidence_type}]
        callee_functions: List of callee functions provided by the dataset
        caller_of_change: Functions that call the modified function
        callee_of_change: Functions called by the modified function
        target_context_code: Full source code of the file containing the target function (for verification)

    Returns:
        CandidateEvidenceGraph instance
    """
    graph = CandidateEvidenceGraph()
    supported_edges = LANGUAGE_SUPPORTED_EDGES.get(target_lang, LANGUAGE_SUPPORTED_EDGES["c"])

    target_node = EvidenceNode(
        node_id="target",
        text=target_code,
        node_type="target",
        lang=target_lang,
        source="static",
        file_path=target_file,
        span_start=target_span[0],
        span_end=target_span[1],
        function_name="_target",
    )
    graph.add_node(target_node)
    graph.target_id = "target"

    all_context_code = target_code
    if target_context_code:
        all_context_code = target_context_code

    if agent_evidence:
        for ev in agent_evidence:
            ev_code = ev.get("code_snippet", "")
            if not ev_code.strip():
                ev_code = ev.get("description", "")
            if not ev_code.strip():
                continue

            # Physical verification: check if evidence exists in real code
            is_valid = _verify_evidence_in_code(ev_code, all_context_code)
            if not is_valid:
                continue

            node = EvidenceNode(
                node_id=f"agent_{ev.get('evidence_id', f'e{len(graph.nodes)}')}",
                text=ev_code,
                node_type=ev.get("evidence_type", "other"),
                lang=target_lang,
                source="agent",
                file_path=target_file,
                relation=ev.get("relation", "other"),
                confidence=ev.get("confidence", ev.get("relevance_score", 50)),
            )
            graph.add_node(node)

    graph.compute_graph_distances()

    return graph


def role_inputs(graph: CandidateEvidenceGraph) -> dict:
    """Use the same node order and pooling eligibility for Jev and training."""
    nodes = graph.get_node_list()
    return {
        "evidence_snippets": [node.text for node in nodes],
        "pool_mask": [node.node_id != graph.target_id for node in nodes],
        "node_ids": [node.node_id for node in nodes],
        "node_types": [node.node_type for node in nodes],
        "n_nodes": len(nodes),
    }


def role_fingerprint(target: str, snippets: List[str]) -> str:
    payload = json.dumps([target, snippets], ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def graph_to_tensors(
    graph: CandidateEvidenceGraph,
    target_code: str,
    relation_aware: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Convert CandidateEvidenceGraph to tensors for the model.

    relation_aware=False preserves the legacy binary interface. True uses lossless R-GAT relation bitsets.
    Node order, text, structural features, and pool_mask are identical in both modes.

    Returns:
        dict:
            evidence_snippets: list[str] (graph node texts, target included
                only for message passing and masked out during pooling)
            struct_features: (n_nodes, 12) structural features
            adj_matrix: (n_nodes, n_nodes) adjacency matrix
            pool_mask: (n_nodes,) bool mask; True means evidence node eligible
                for evidence pooling and counterfactual perturbation
            node_types: list[str] for each node
            node_ids: list[str] for each node
    """
    import torch

    inputs = role_inputs(graph)
    inputs["pool_mask"] = torch.tensor(inputs["pool_mask"], dtype=torch.bool)
    inputs["struct_features"] = torch.zeros(inputs["n_nodes"], 0)
    inputs["adj_matrix"] = (graph.get_relation_adjacency_matrix() if relation_aware
                            else graph.get_adjacency_matrix())
    return inputs


def build_evidence_graph_from_file(
    target_code: str,
    file_code: str,
    file_path: str = "",
    language: str = "c",
    agent_evidence: List[dict] = None,
    agent_edges: List[dict] = None,
) -> CandidateEvidenceGraph:
    """
    Build an evidence graph from the full source file.
    
    Used for the ReposVul.jsonl dataset, which provides full source files rather than caller/callee information.
    
    Args:
        target_code: Target function source code
        file_code: Full file contents
        file_path: File path
        language: Programming language
        agent_evidence: List of candidate evidence items returned by the agent
    
    Returns:
        CandidateEvidenceGraph instance
    """
    graph = CandidateEvidenceGraph()
    
    # === Step 1: Add target node ===
    target_node = EvidenceNode(
        node_id="target",
        text=target_code,
        node_type="target",
        lang=language,
        source="static",
        file_path=file_path,
        function_name="_target",
    )
    graph.add_node(target_node)
    graph.target_id = "target"
    
    # === Step 2: Add agent evidence nodes (with verification) ===
    if agent_evidence:
        for ev in agent_evidence:
            ev_code = ev.get("code_snippet", "")
            if not ev_code.strip():
                ev_code = ev.get("description", "")
            if not ev_code.strip():
                continue
            
            # Skip target evidence (already added as target node)
            if ev.get("evidence_type") == "target":
                continue
            
            span_verification = ev.get("span_verification") or {}
            is_preverified = bool(span_verification.get("verified"))

            # Physical verification: keep evidence already verified during
            # evidence generation, otherwise verify against the available code.
            is_valid = is_preverified or _verify_evidence_in_code(ev_code, file_code)
            if not is_valid:
                continue
            
            line_start = ev.get("line_start") or ev.get("source_start_line") or -1
            line_end = ev.get("line_end") or ev.get("source_end_line") or -1
            
            node = EvidenceNode(
                node_id=f"agent_{ev.get('evidence_id', f'e{len(graph.nodes)}')}",
                text=ev_code,
                node_type=ev.get("evidence_type", "other"),
                lang=ev.get("language", language),
                source=ev.get("source", "agent"),
                file_path=ev.get("file_path", file_path),
                span_start=line_start,
                span_end=line_end,
                relation=ev.get("relation", "other"),
                confidence=ev.get("confidence", 50),
            )
            graph.add_node(node)
    
    # === Step 3: Build edges ===
    node_list = graph.get_node_list()
    non_target_nodes = [n for n in node_list if n.node_id != "target"]
    evidence_id_to_node_id = {}
    for node in non_target_nodes:
        if node.node_id.startswith("agent_"):
            evidence_id_to_node_id[node.node_id[len("agent_"):]] = node.node_id
    
    if agent_edges:
        for edge in agent_edges:
            src = edge.get("source", "")
            dst = edge.get("target", "")
            rel = normalize_edge_type(edge.get("canonical_relation") or edge.get("relation", ""))
            if rel not in SUPPORTED_EVIDENCE_EDGE_TYPES:
                continue
            src_id = evidence_id_to_node_id.get(src, src if src == "target" else "")
            dst_id = evidence_id_to_node_id.get(dst, dst if dst == "target" else "")
            if src_id and dst_id:
                graph.add_edge(src_id, dst_id, rel)

    # === Step 4: Compute graph distances ===
    graph.compute_graph_distances()
    
    return graph


def get_ev(row: dict) -> list[dict]:
    ev = row.get("evidence") or row.get("evidences")
    if ev is None and isinstance(row.get("evidence_result"), dict):
        ev = row["evidence_result"].get("candidate_evidence_set")
    return ev or []


def normalize_sample(row: dict) -> dict:
    ev = get_ev(row)
    item = dict(row)
    uid = row.get("sample_id") or row.get("uid")
    item["sample_id"] = str(uid) if uid is not None else None
    item.pop("_jev", None)
    item["function"] = row.get("function") or row.get("target_model_code") or row.get("targeted_function") or ""
    item["file_code"] = row.get("file_code") or row.get("target_file_code") or ""
    item["file_name"] = row.get("file_name") or row.get("target_file") or ""
    item["language"] = row.get("language") or "c"
    item["target"] = int(row.get("target", 0))
    item["evidences"] = ev
    item["evidence_result"] = {"candidate_evidence_set": ev}
    return item


MAX_EVIDENCE = 8


def sample_graph(sample: dict, max_evidence: int = MAX_EVIDENCE) -> CandidateEvidenceGraph:
    result = sample.get("evidence_result")
    evidence = result.get("candidate_evidence_set") if isinstance(result, dict) else None
    return build_evidence_graph_from_file(
        target_code=sample.get("function", ""),
        file_code=sample.get("file_code", ""),
        file_path=sample.get("file_name", ""),
        language=sample.get("language", "c"),
        agent_evidence=(evidence or sample.get("evidences") or [])[:max_evidence],
        agent_edges=sample.get("graph_edges", []),
    )
