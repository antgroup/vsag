# VSAG index diagnosis report

## Summary

| Field | Value |
| --- | --- |
| index type | hgraph |
| analysis type | search |
| status | partial |
| consistency | weak_snapshot |
| reference | none (unknown) - groundtruth not provided |
| report version | 1 |
| index name | hgraph |
| dim | 128 |
| data type | float32 |
| metric type | l2 |
| num elements | 1000 |
| vsag version | 0.15.0 |
| sample count | 100 |
| topk | 10 |
| findings | 0 critical, 0 warning, 2 info |

## Findings

| Severity | Code | Finding | Recommendation |
| --- | --- | --- | --- |
| **INFO** | `skipped-analysis:groundtruth` | Analysis step skipped: groundtruth - not evaluated: groundtruth not provided | Re-run the analysis with the inputs required by groundtruth to evaluate it. |
| **INFO** | `skipped-analysis:recall_query` | Analysis step skipped: recall_query - not evaluated: groundtruth not provided | Re-run the analysis with the inputs required by recall_query to evaluate it. |

## Metrics

| Metric | Value |
| --- | --- |
| total_count | 1000 |
| deleted_count | 0 |
| connect_components | 1 |
| maximal_component_size | 1000 |
| average_degree | 20 |
| duplicate_ratio | 0 |
| recall_base | 0.96 |

## Not evaluated

- `groundtruth`: groundtruth not provided
- `recall_query`: groundtruth not provided
