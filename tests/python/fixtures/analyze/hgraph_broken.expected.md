# VSAG index diagnosis report

## Summary

| Field | Value |
| --- | --- |
| index type | hgraph |
| analysis type | search |
| status | complete |
| consistency | weak_snapshot |
| reference | exact (groundtruth) |
| report version | 1 |
| index name | hgraph |
| dim | 128 |
| data type | float32 |
| metric type | l2 |
| num elements | 1000 |
| vsag version | 0.15.0 |
| sample count | 100 |
| topk | 10 |
| findings | 1 critical, 5 warning, 1 info |

## Findings

| Severity | Code | Finding | Recommendation |
| --- | --- | --- | --- |
| **CRITICAL** | `low-recall-base` | Recall on the base data is low - recall_base=0.55 is below the 0.90 threshold (critical threshold 0.70). | Raise ef_search or the graph degree, and check the quantization parameters of the index. |
| **WARNING** | `deleted-ratio` | Many deleted elements remain in the index - deleted_count=400 is 40.0% of total_count=1000, above the 20% threshold. | Rebuild the index or run a compaction so that deleted elements no longer degrade the search. |
| **WARNING** | `hgraph-components` | Proximity graph is fragmented - the proximity graph is fragmented (connect_components=3); a healthy graph is a single connected component covering at least 99% of the index. | Rebuild the index, or raise the graph degree (max_degree) so that the graph stays connected. |
| **WARNING** | `low-average-degree` | Average node degree is low - average_degree=1.5 is below 4.00; a sparse graph limits recall and hurts connectivity. | Raise max_degree (or base_degree in the build parameters) and rebuild the index. |
| **WARNING** | `low-recall-query` | Recall on the query sample is low - recall_query=0.55 is below the 0.90 threshold. | Raise ef_search, or increase the number of analyzed queries to confirm the result. |
| **WARNING** | `quantization-bias` | Quantization bias is high - quantization_bias_ratio=0.3, quantization_bias_ratio_query=0.31; the threshold is 0.10. | Enable reorder (reorder=true) or switch to a finer quantizer such as sq8/fp32 to reduce the quantization bias. |
| **INFO** | `duplicate-ratio` | Many duplicate vectors in the index - duplicate_ratio=0.2 is above the 0.10 informational threshold. | Deduplicate the base data if the duplicates are not intentional; they waste memory and build time. |

## Metrics

| Metric | Value |
| --- | --- |
| total_count | 1000 |
| deleted_count | 400 |
| connect_components | 3 |
| maximal_component_size | 500 |
| average_degree | 1.5 |
| duplicate_ratio | 0.2 |
| proximity_recall_neighbor | 0.4 |
| recall_base | 0.55 |
| recall_query (analysis) | 0.55 |
| time_cost_query | 1.8 |
| time_cost_query (analysis) | 2.2 |
| avg_distance_base | 2.31 |
| avg_distance_query (analysis) | 2.44 |
| result_count (analysis) | 10 |
| quantization_bias_ratio | 0.3 |
| quantization_inversion_count_rate | 0.01 |
| quantization_bias_ratio_query (analysis) | 0.31 |
| quantization_inversion_count_rate_query (analysis) | 0.01 |
| in_degree_distribution | 4 entries |
| out_degree_distribution | 4 entries |

## Missed recall

| Item | Value |
| --- | --- |
| reference type | exact (groundtruth) |
| samples | 1 queries |
| cause graph | 12 |
| cause quantization | 5 |
