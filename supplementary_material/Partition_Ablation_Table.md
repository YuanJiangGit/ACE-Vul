The main experiments on ReposVul use project-disjoint train/validation/test partitions to evaluate generalization to unseen projects. This supplementary material examines the sensitivity of detection performance to the ablation of partition strategy by comparing the project-disjoint split with the random and chronological splits.
In the random split, instances are randomly assigned to the training, validation, and test sets. In the project-disjoint split, all files from the same project are assigned to the same partition. In the chronological split, instances are partitioned in temporal order, with earlier instances used for training, followed by validation and test instances from progressively later periods.

| Partition | Ablation | Acc | P | R | F1 |
|---|---|---:|---:|---:|---:|
| Chronological split | Single role reasoning | 0.878 | 0.644 | 0.649 | 0.647 |
| Chronological split | No Graph reasoning | 0.855 | 0.560 | 0.731 | 0.634 |
| Chronological split | Stage I only | 0.829 | 0.502 | 0.784 | 0.612 |
| Chronological split | Full framework | 0.865 | 0.566 | 0.933 | 0.704 |
| Random split | Single role reasoning | 0.937 | 0.686 | 0.805 | 0.741 |
| Random split | No Graph reasoning | 0.946 | 0.714 | 0.862 | 0.781 |
| Random split | Stage I only | 0.940 | 0.685 | 0.851 | 0.759 |
| Random split | Full framework | 0.959 | 0.778 | 0.885 | 0.828 |
| Project-disjoint split | Single role reasoning | 0.936 | 0.680 | 0.805 | 0.737 |
| Project-disjoint split | No Graph reasoning | 0.943 | 0.736 | 0.770 | 0.753 |
| Project-disjoint split | Stage I only | 0.928 | 0.642 | 0.805 | 0.714 |
| Project-disjoint split | Full framework | 0.945 | 0.693 | 0.908 | 0.786 |


The single-role reasoning variant retains graph reasoning and learnable evidence weighting but replaces the separate Support and Contradiction roles with a single importance score used to aggregate repository evidence. Compared with the complete framework, the single-role variant achieves a lower F1-score of 0.647, 0.741 and 0.737 under the chronological, random and project-disjoint partitions. The complete framework increases the F1-score to 0.704, 0.828 and 0.786 under the same partitions, corresponding to a relative improvement of 8.8%, 11.7% and 6.6%. This result indicates that the performance gain cannot be explained solely by assigning learnable importance to evidence nodes. Explicitly separating supporting and contradicting evidence provides additional discriminative information for vulnerability prediction.


To evaluate the contribution of the evidence graph, we construct a no-graph reasoning variant that removes all graph edges and bypasses target-conditioned message passing. The role-decision and evidence pooling modules operate directly on independently encoded node representations $\mathbf{z}_i^{(0)}$ rather than graph-enhanced representations $\mathbf{z}_i$, while the remaining components are kept unchanged. This variant achieves an F1-score of 0.634, 0.781 and 0.753 under the three partition strategies, which is 0.070, 0.047 and 0.033 lower than the complete framework under the same partitions. The result indicates that independently processing evidence nodes does not fully capture interactions among related repository evidence, and that graph-based message passing provides additional information for file-level prediction.


The Stage-I only training strategy achieve F1-scores of 0.612, 0.759 and 0.714 under the three partition strategies, respectively. In contrast, the complete Stage-I+II strategy achieves the highest F1-score of 0.704, 0.828 and 0.786, corresponding to relative improvements of 15.0\%, 9.1\% and 10.1\% over Stage-I only, respectively. These results indicate that neither stage alone is sufficient. Stage I provides a strong supervised initialization, while Stage II further improves the learned evidence representations through counterfactual fine-tuning. Combining the two stages consistently produces the best overall performance.
