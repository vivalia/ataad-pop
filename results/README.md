# Public aggregate results

The PDFs follow the long-form manuscript numbering. Use the analysis names
below when comparing shorter versions with different figure numbers.

- [Three-task audit](aggregated/primary/task_triage_common_pipeline.csv) and
  [arch pair decomposition](aggregated/primary/arch_auc_pair_decomposition.csv).
- [Frozen Bentall validation](aggregated/primary/pooled_metrics_environment_bootstrap_ci.csv)
  and [retrained domain ablations](aggregated/ablation/domain_ablation_pooled_metrics.csv).
- [Selective comparison](aggregated/uncertainty/selective_matched.csv):
  the selected rows report AUROC and bootstrap limits. In random rows the
  limits are the 2.5th and 97.5th percentiles of 500 draws matching the
  selected event and non-event counts within each surgeon, not confidence
  intervals. This label-dependent comparison is retrospective. The separate
  [Bentall sensitivity table](aggregated/uncertainty/selective_performance.csv)
  matches only the number retained per surgeon. The public formal validation
  script generates that size-only analysis, not the matched CABG comparison.

The tables reproduce reported aggregate performance, calibration, selective-prediction, missingness-stress, subgroup, domain-ablation, and algorithm-benchmark results. Exact regeneration requires authorized access to the controlled clinical dataset described in [`docs/DATA_ACCESS.md`](../docs/DATA_ACCESS.md).

These results estimate concordance with recorded historical operative decisions and must not be interpreted as causal treatment-effect evidence.

