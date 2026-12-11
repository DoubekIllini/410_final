# JobFit evaluation (silver labels)

- Postings: 327  |  Resumes (queries): 5  |  Judged pairs: 1635  |  Relevant (grade >= 1.0): 470
- Metrics are averaged over resumes. Unjudged postings count as not relevant.

> Silver labels come from matching posting titles to each resume's target role. They only sanity-check the pipeline; report the human-label results.

## Systems

| System | NDCG@5 | NDCG@10 | P@5 | P@10 | MAP | MRR |
|---|---|---|---|---|---|---|
| BM25 | 0.780 | 0.765 | 0.920 | 0.920 | 0.693 | **1.000** |
| Embeddings (centroid) | 0.756 | 0.723 | 0.960 | 0.920 | 0.722 | **1.000** |
| Embeddings (max-sim) | 0.644 | 0.603 | 0.840 | 0.780 | 0.611 | **1.000** |
| Hybrid (alpha=0.5) | 0.812 | 0.776 | 0.920 | 0.920 | **0.756** | **1.000** |
| Hybrid max-sim (alpha=0.5) | **0.886** | **0.787** | **1.000** | **0.960** | 0.742 | **1.000** |
| Reciprocal-rank fusion | 0.849 | 0.776 | 0.920 | 0.900 | 0.748 | **1.000** |

## Hybrid weight sweep (score = alpha * BM25 + (1 - alpha) * embeddings)

| System | NDCG@5 | NDCG@10 | P@5 | P@10 | MAP | MRR |
|---|---|---|---|---|---|---|
| alpha=0.0 (embeddings only) | 0.756 | 0.723 | **0.960** | 0.920 | 0.722 | **1.000** |
| alpha=0.1 | 0.792 | 0.724 | 0.920 | 0.920 | 0.736 | **1.000** |
| alpha=0.2 | 0.819 | 0.724 | 0.920 | 0.880 | 0.744 | **1.000** |
| alpha=0.3 | 0.824 | 0.741 | 0.920 | 0.900 | 0.751 | **1.000** |
| alpha=0.4 | **0.830** | 0.759 | 0.920 | 0.920 | 0.755 | **1.000** |
| alpha=0.5 | 0.812 | 0.776 | 0.920 | 0.920 | **0.756** | **1.000** |
| alpha=0.6 | 0.811 | 0.767 | 0.920 | 0.920 | 0.752 | **1.000** |
| alpha=0.7 | 0.813 | **0.793** | 0.920 | 0.920 | 0.745 | **1.000** |
| alpha=0.8 | 0.786 | 0.782 | 0.920 | **0.940** | 0.730 | **1.000** |
| alpha=0.9 | 0.777 | 0.763 | 0.920 | 0.920 | 0.711 | **1.000** |
| alpha=1.0 (BM25 only) | 0.780 | 0.765 | 0.920 | 0.920 | 0.693 | **1.000** |

## Per-resume NDCG@10

| Resume | BM25 | Embeddings (centroid) | Embeddings (max-sim) | Hybrid (alpha=0.5) | Hybrid max-sim (alpha=0.5) | Reciprocal-rank fusion |
|---|---|---|---|---|---|---|
| backend_swe | 0.535 | 0.469 | 0.215 | 0.457 | 0.427 | 0.470 |
| data_science | 0.909 | 0.937 | 0.956 | 0.951 | 1.000 | 0.905 |
| frontend_web | 0.829 | 0.737 | 0.620 | 0.888 | 0.867 | 0.840 |
| data_analyst | 0.659 | 0.596 | 0.661 | 0.744 | 0.766 | 0.770 |
| marketing | 0.894 | 0.878 | 0.563 | 0.840 | 0.874 | 0.893 |
