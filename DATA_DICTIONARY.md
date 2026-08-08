# Data Dictionary

This dictionary describes the released documentation, data, and result artifacts. Row counts exclude each CSV header. Files in `documentation/` contain the redacted blank historical expert evaluation form and the historical student instructions; files in `data/` are source inventories, de-identified inputs, retained evidence, or exact experimental retrieval assets; files in `results/` are derived outputs. Completed questionnaires, completed-questionnaire scans, and direct participant identifiers are not included.

## Documentation Files

### `documentation/historical_expert_evaluation_form_redacted.pdf`

Redacted blank 12-page expert evaluation form. Page 1 contains the exact ordinal-preference, relevance, variety, tie-handling, and independence instructions. Pages 2-12 contain the 11 query sheets, each with eight anonymized 10-name recommendation lists and blank rating fields. A personalized greeting and the marketplace name are redacted; completed responses and participant information are absent. PDF document metadata is sanitized.

### `documentation/historical_student_evaluator_instructions.txt`

Verbatim transcription of the blank instructions supplied to the historical student evaluators. It records the study explanation, rating task, and guidance shown to participants. Original spelling, punctuation, and wording are preserved; line wrapping and supplied Markdown emphasis markers are omitted.

## Common Fields and Conventions

- `evaluator_id` and `respondent_id`: de-identified codes; they are not names, emails, or participant identifiers outside this package.
- `query_id`: scenario code such as `Q1`; expert history includes Q1-Q11, while computational retrieval uses ten scenarios.
- `method` or `condition`: evaluated reranker or first-stage retrieval configuration.
- `score`: historical list-level rating; its scale is defined by the file and accompanying analysis.
- `relevance`: candidate judgment where 0 = not relevant, 1 = plausible, and 2 = strongly relevant.
- `nDCG@10`: normalized discounted cumulative gain at rank 10.
- `precision@10` or `P@10`: proportion of top-10 candidates judged relevant (relevance >= 1).
- `pooled MAP@100`: average precision at 100 relative to judged-relevant candidates in the frozen pool.
- `pooled relative recall`: judged-relevant candidates retrieved by a depth divided by all judged-relevant candidates for that query; it is not exhaustive inventory recall.
- Confidence-interval columns ending in `_low` and `_high` contain the stated lower and upper 95% bounds.
- `raw_p_value` is unadjusted; `holm_adjusted_p_value` applies Holm family-wise correction within the documented comparison family.

## CSV Files

### `data/inventory_sample_30000.csv`

The exact fixed experimental inventory. Its public row order is a deterministic publication-only permutation; the set of domain names is unchanged. Vector positions are mapped separately by `data/vectorstore/metadata.json`.

Rows: 30,000

Columns: `domain`

### `data/inventory_full_697291.csv`

The exact marketplace-scale inventory used for the generation-then-filter cross-check. Its public row order is a deterministic publication-only permutation; the set of domain names is unchanged.

Rows: 697,291

Columns: `domain`

### `data/domain_name_descriptions_29999.zip`

Archive containing the 29,999 retained generated description files, an internal SHA-256 manifest, and `MISSING_FROM_RETAINED_CORPUS.txt`. The missing retained text file is `0uz.com`; its vector and metadata entry are present in the exact released index.

### `data/vectorstore/faiss_index_l2.index`

Exact 30,000-vector normalized inner-product FAISS index used for the historical retrieval stage. The vector dimension and entry count are verified by `analysis/verify_source_materials.py`.

### `data/vectorstore/metadata.json`

Ordered 30,000-entry mapping from FAISS vector position to domain name and historical description-file path.

### `data/source_materials_manifest.json`

Counts, byte sizes, file and membership SHA-256 hashes, publication-order metadata, release authorization scope, and the retained-description exception for the released source materials.

### `data/expert_anonymized_mapped.csv`

Long-form de-identified historical expert list ratings.

Rows: 2,640

Columns: `evaluator_id`, `evaluation_block`, `query_id`, `method_number`, `method`, `metric`, `score`

### `data/expert_query_catalog.csv`

Expert query identifiers and query text used to decode the retained evaluation blocks.

Rows: 11

Columns: `query_id`, `source_pdf_page`, `business_or_website_description`

### `data/final_relevance_qrels.csv`

Final adjudicated 0-2 candidate-level relevance judgments for the frozen retrieval pool.

Rows: 1,044

Columns: `candidate_id`, `query_id`, `domain_name`, `relevance`

### `data/generation_filter_full_inventory_runs.csv`

Per-call generation counts and inventory matches for both fixed inventories.

Rows: 200

Columns: `query_id`, `run`, `generated_unique`, `sample_30k_hits`, `sample_30k_hit_names`, `full_697k_hits`, `full_697k_hit_names`, `full_hits_outside_sample`

### `data/generation_filter_hit_evidence.csv`

Candidate-level generation hits with query and run provenance.

Rows: 279

Columns: `inventory`, `query_id`, `run`, `hit_domain_name`, `query`

### `data/generation_filter_raw_responses.csv`

Preserved 200 generation-baseline prompts, raw responses, and parsed names.

Rows: 200

Columns: `query_id`, `run`, `query`, `generation_filter_test_query`, `raw_response`, `parsed_domains`, `inventory_hits`

### `data/historical_queries_from_logs.csv`

Historical computational queries parsed from the retained query logs.

Rows: 10

Columns: `query_id`, `original_query`, `expanded_query`, `source_log`

### `data/query_scenarios_original_and_expanded.csv`

Original and expanded computational query scenarios used in retrieval.

Rows: 10

Columns: `query_id`, `log_file`, `original_query`, `expanded_query`, `historical_cosine_top_10`

### `data/query_scenarios_retrieval_annotation.csv`

Ten query scenarios used for the post-review candidate-level retrieval exercise.

Rows: 10

Columns: `query_id`, `log_file`, `original_query`, `expanded_query`, `historical_cosine_top_10`, `annotation_query_source`

### `data/student_anonymized_complete_179_sensitivity.csv`

Student sensitivity dataset with the one unresolved exact duplicate removed.

Rows: 4,296

Columns: `respondent_id`, `query`, `method_number`, `method`, `score`

### `data/student_anonymized_complete_180.csv`

Long-form de-identified ratings for the 180 complete student responses.

Rows: 4,320

Columns: `respondent_id`, `query`, `method_number`, `method`, `score`

### `results/dataset_tld_distribution.csv`

Derived inventory-characterization artifact.

Rows: 966

Columns: `dataset`, `tld`, `count`, `percent`

### `results/expert_adjusted_means_ordinal.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 8

Columns: `metric`, `method`, `adjusted_mean_equal_weight_across_queries`, `cluster_robust_se`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `clusters`, `observations`

### `results/expert_adjusted_means_relevance.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 8

Columns: `metric`, `method`, `adjusted_mean_equal_weight_across_queries`, `cluster_robust_se`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `clusters`, `observations`

### `results/expert_adjusted_means_variety.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 8

Columns: `metric`, `method`, `adjusted_mean_equal_weight_across_queries`, `cluster_robust_se`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `clusters`, `observations`

### `results/expert_descriptives_by_method.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 24

Columns: `metric`, `method`, `n_blocks`, `n_evaluators`, `mean`, `sd`, `median`, `evaluator_cluster_bootstrap_95_ci_low`, `evaluator_cluster_bootstrap_95_ci_high`

### `results/expert_descriptives_by_query_method.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 264

Columns: `metric`, `query_id`, `method`, `n_blocks`, `n_evaluators`, `mean`, `sd`, `se`, `t_95_ci_low`, `t_95_ci_high`

### `results/expert_krippendorff_alpha.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 36

Columns: `metric`, `scope`, `krippendorff_alpha_ordinal`, `evaluators_with_data`, `query_method_units`, `ratings_after_within_evaluator_duplicate_aggregation`, `duplicate_handling`

### `results/expert_pairwise_ordinal.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 28

Columns: `metric`, `method_a`, `method_b`, `adjusted_difference_b_minus_a`, `cluster_robust_se`, `cluster_t_statistic`, `cluster_df`, `raw_p_value`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `holm_adjusted_p_value`

### `results/expert_pairwise_relevance.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 28

Columns: `metric`, `method_a`, `method_b`, `adjusted_difference_b_minus_a`, `cluster_robust_se`, `cluster_t_statistic`, `cluster_df`, `raw_p_value`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `holm_adjusted_p_value`

### `results/expert_pairwise_variety.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 28

Columns: `metric`, `method_a`, `method_b`, `adjusted_difference_b_minus_a`, `cluster_robust_se`, `cluster_t_statistic`, `cluster_df`, `raw_p_value`, `cluster_t_95_ci_low`, `cluster_t_95_ci_high`, `holm_adjusted_p_value`

### `results/expert_preference_tie_aware_pairwise.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 28

Columns: `method_a`, `method_b`, `blocks`, `wins_for_b`, `ties`, `wins_for_a`, `median_difference_b_minus_a`, `paired_rank_biserial_b_minus_a`, `wilcoxon_raw_p_value`, `caution`, `wilcoxon_holm_adjusted_p_value`

### `results/expert_query_counts.csv`

Derived historical expert-evaluation analysis artifact.

Rows: 11

Columns: `query_id`, `evaluation_blocks`, `evaluators`

### `results/generation_baseline_candidate_flow.csv`

Derived generation-baseline accounting artifact.

Rows: 9

Columns: `stage`, `count`

### `results/generation_baseline_cost_and_probability.csv`

Wilson intervals, expected candidates, costs, and cost multiples for ten hits.

Rows: 2

Columns: `inventory`, `denominator_run_level_unique_candidate_occurrences`, `hit_occurrences`, `observed_hit_probability`, `wilson_95_probability_low`, `wilson_95_probability_high`, `expected_candidates_for_10_hits`, `expected_candidates_95_low`, `expected_candidates_95_high`, `estimated_cost_for_10_hits_usd`, `estimated_cost_95_low_usd`, `estimated_cost_95_high_usd`, `cost_multiple_vs_complete_gpt4o_mini_search`, `cost_multiple_95_low`, `cost_multiple_95_high`

### `results/generation_baseline_hit_evidence.csv`

Derived generation-baseline accounting artifact.

Rows: 279

Columns: `inventory`, `query_id`, `run`, `matched_domain_name`, `query`, `evidence_scope`

### `results/historical_complete_cosine_top100.csv`

Historical-query or recommendation-list extraction artifact.

Rows: 1,000

Columns: `query_id`, `condition`, `rank`, `domain_name`, `source_log`

### `results/historical_final_recommendation_lists.csv`

Historical-query or recommendation-list extraction artifact.

Rows: 800

Columns: `query_id`, `method`, `rank`, `domain_name`, `source_log`

### `results/historical_reranking_membership_validation.csv`

Historical-query or recommendation-list extraction artifact.

Rows: 60

Columns: `query_id`, `method`, `returned_lines`, `valid_unique_top100_names`, `final_list_size`, `all_final_names_in_top100`

### `results/objective_diversity_existing_lists.csv`

Per-query objective intra-list diversity for all eight historical methods.

Rows: 80

Columns: `query_id`, `method_historical_label`, `historical_model_label_retained`, `objective_intra_list_diversity`

### `results/objective_diversity_existing_summary.csv`

Method-level objective-diversity means, SDs, and query-bootstrap intervals.

Rows: 8

Columns: `method_historical_label`, `historical_model_label_retained`, `query_count`, `mean_objective_intra_list_diversity`, `sd_across_queries`, `bootstrap_95_ci_low`, `bootstrap_95_ci_high`

### `results/retrieval_annotation_bge_depth_lambda_sensitivity.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 210

Columns: `query_id`, `candidate_depth`, `method`, `lambda`, `top_10`, `mean_query_similarity`, `objective_intra_list_diversity`

### `results/retrieval_annotation_bge_rankings_top200.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 8,000

Columns: `query_id`, `condition`, `rank`, `domain_name`, `cosine_similarity`

### `results/retrieval_annotation_bm25_rankings_top200.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 4,000

Columns: `query_id`, `condition`, `query_text`, `rank`, `domain_name`, `score`

### `results/retrieval_annotation_openai_complete_top100.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 1,000

Columns: `query_id`, `condition`, `rank`, `domain_name`, `source_file`

### `results/retrieval_bge_depth_lambda_sensitivity.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 210

Columns: `query_id`, `candidate_depth`, `method`, `lambda`, `top_10`, `mean_query_similarity`, `objective_intra_list_diversity`

### `results/retrieval_bge_depth_lambda_summary.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 21

Columns: `candidate_depth`, `method`, `lambda`, `queries`, `mean_query_similarity`, `sd_query_similarity`, `mean_objective_diversity`, `sd_objective_diversity`

### `results/retrieval_bge_depth_top10_stability.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 210

Columns: `query_id`, `method`, `lambda`, `candidate_depth`, `reference_depth`, `top10_overlap_with_depth_100`, `top10_jaccard_with_depth_100`

### `results/retrieval_bge_depth_top10_stability_summary.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 21

Columns: `method`, `lambda`, `candidate_depth`, `queries`, `mean_top10_overlap`, `mean_top10_jaccard`

### `results/retrieval_bge_open_source_rankings_top200.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 8,000

Columns: `query_id`, `condition`, `rank`, `domain_name`, `cosine_similarity`

### `results/retrieval_bm25_rankings_top200.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 4,000

Columns: `query_id`, `condition`, `query_text`, `rank`, `domain_name`, `score`

### `results/retrieval_bm25_top10_overlap.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 20

Columns: `query_id`, `condition`, `top_10_overlap_with_historical_complete_cosine`, `jaccard_top_10`

### `results/retrieval_condition_top10_overlap.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 60

Columns: `query_id`, `condition`, `top10_overlap_with_historical_openai_complete`, `top10_jaccard_with_historical_openai_complete`

### `results/retrieval_condition_top10_overlap_summary.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 6

Columns: `condition`, `queries`, `mean_top10_overlap`, `sd_top10_overlap`, `mean_top10_jaccard`

### `results/retrieval_depth_sensitivity_table.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 3

Columns: `candidate_depth`, `ndcg_at_10`, `ndcg_at_10_ci_low`, `ndcg_at_10_ci_high`, `precision_at_10`, `precision_at_10_ci_low`, `precision_at_10_ci_high`, `mean_query_similarity`, `mean_objective_diversity`, `mean_top_10_overlap_with_k_100`, `mean_top_10_jaccard_with_k_100`

### `results/retrieval_key_pairwise_comparisons_table.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 5

Columns: `metric`, `comparison`, `mean_difference`, `paired_effect_dz`, `paired_bootstrap_95_ci_low`, `paired_bootstrap_95_ci_high`, `exact_sign_flip_raw_p_value`, `holm_adjusted_p_value`

### `results/retrieval_lambda_sensitivity_table.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 6

Columns: `candidate_depth`, `lambda`, `ndcg_at_10`, `ndcg_at_10_ci_low`, `ndcg_at_10_ci_high`, `precision_at_10`, `precision_at_10_ci_low`, `precision_at_10_ci_high`, `mean_query_similarity`, `mean_objective_diversity`

### `results/retrieval_metrics_baseline_pairwise.csv`

Paired retrieval-condition comparisons with exact sign-flip and Holm p-values.

Rows: 141

Columns: `metric`, `method_a`, `method_b`, `queries`, `mean_difference_b_minus_a`, `paired_effect_dz`, `paired_bootstrap_95_ci_low`, `paired_bootstrap_95_ci_high`, `exact_sign_flip_raw_p_value`, `holm_adjusted_p_value`

### `results/retrieval_metrics_by_query.csv`

Candidate-level retrieval metrics by query, condition, and depth.

Rows: 1,120

Columns: `query_id`, `condition`, `depth`, `retrieved_at_depth`, `judged_at_depth`, `judged_fraction_at_depth`, `ndcg`, `pooled_precision_lower_bound`, `precision_among_judged`, `pooled_average_precision`, `pooled_relative_recall`

### `results/retrieval_metrics_summary.csv`

Query-bootstrap retrieval metric summaries by condition.

Rows: 90

Columns: `condition`, `metric`, `queries`, `mean`, `bootstrap_95_ci_low`, `bootstrap_95_ci_high`

### `results/retrieval_primary_baselines_table.csv`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Rows: 7

Columns: `condition`, `method`, `ndcg_at_10`, `ndcg_at_10_ci_low`, `ndcg_at_10_ci_high`, `precision_at_10`, `precision_at_10_ci_low`, `precision_at_10_ci_high`, `pooled_map_at_100`, `pooled_map_at_100_ci_low`, `pooled_map_at_100_ci_high`, `pooled_relative_recall_at_50`, `pooled_relative_recall_at_50_ci_low`, `pooled_relative_recall_at_50_ci_high`, `pooled_relative_recall_at_100`, `pooled_relative_recall_at_100_ci_low`, `pooled_relative_recall_at_100_ci_high`, `pooled_relative_recall_at_200`, `pooled_relative_recall_at_200_ci_low`, `pooled_relative_recall_at_200_ci_high`

### `results/student_descriptives_deduplicated_179_sensitivity.csv`

Derived student-evaluation analysis artifact.

Rows: 32

Columns: `analysis`, `scope`, `method`, `n`, `mean`, `sd`, `bootstrap_95_ci_low`, `bootstrap_95_ci_high`

### `results/student_descriptives_inclusive_180.csv`

Derived student-evaluation analysis artifact.

Rows: 32

Columns: `analysis`, `scope`, `method`, `n`, `mean`, `sd`, `bootstrap_95_ci_low`, `bootstrap_95_ci_high`

### `results/student_pairwise_deduplicated_179_sensitivity.csv`

Derived student-evaluation analysis artifact.

Rows: 28

Columns: `analysis`, `method_a`, `method_b`, `mean_difference_b_minus_a`, `paired_effect_dz`, `raw_p_value`, `holm_adjusted_p_value`

### `results/student_pairwise_inclusive_180.csv`

Derived student-evaluation analysis artifact.

Rows: 28

Columns: `analysis`, `method_a`, `method_b`, `mean_difference_b_minus_a`, `paired_effect_dz`, `raw_p_value`, `holm_adjusted_p_value`

## JSON Files

### `results/public_inventory_order_randomization.json`

Audit record for the deterministic publication-only row permutations applied to both released inventory CSVs. It records the algorithm, public labels, row and uniqueness counts, order-independent membership hashes, and pre-/post-permutation file hashes.

### `results/adjudication_finalization_summary.json`

Blinded annotation, agreement, or adjudication artifact.

Top-level keys: `completed_at_utc`, `frozen_pool_pairs`, `matching_independent_scores_accepted`, `disagreements_resolved`, `ordinal_krippendorff_alpha_before_adjudication`, `final_score_counts`, `resolved_to_industry_employee_score`, `resolved_to_author_score`, `resolved_to_intermediate_score`, `all_evaluated_top_10_candidates_judged`, `annotation_pool_changed_after_issue`

### `results/annotation_query_replacement_manifest.json`

Blinded annotation, agreement, or adjudication artifact.

Top-level keys: `created_at_utc`, `target_query_id`, `source_expert_query_id`, `old_query_retained_in_historical_studies`, `new_query`, `new_query_set_sha256`, `openai_query_preparation_cost_usd`, `query_count`, `replacement_outputs`

### `results/annotation_query_replacement_openai_usage.json`

Blinded annotation, agreement, or adjudication artifact.

Top-level keys: `completed_at_utc`, `reason`, `target_query_id`, `source_expert_query_id`, `original_query`, `expanded_query`, `expansion_model`, `expansion_temperature`, `expansion_max_tokens`, `embedding_model`, `expansion_prompt_tokens`, `expansion_completion_tokens`, `embedding_input_tokens`, `actual_cost_usd`, `credentials_stored`

### `results/assessor_rating_agreement.json`

Blinded annotation, agreement, or adjudication artifact.

Top-level keys: `items`, `disagreements`, `krippendorff_alpha_ordinal`

### `results/dataset_characterization.json`

Derived inventory-characterization artifact.

Top-level keys: `full_inventory`, `experimental_sample`, `sampling_verification`, `interpretation_note`

### `results/expert_data_validation.json`

Derived historical expert-evaluation analysis artifact.

Top-level keys: `source`, `evaluation_blocks`, `evaluators`, `blocks_per_evaluator`, `query_ids`, `query_block_counts`, `method_columns_decoded`, `method_key`, `list_randomization`, `exact_duplicate_score_and_query_rows`, `repeated_evaluator_query_assignments`, `interpretation_of_repeated_assignments`, `personal_information_in_release_outputs`

### `results/expert_gee_models.json`

Derived historical expert-evaluation analysis artifact.

Top-level keys: `ordinal`, `relevance`, `variety`

### `results/expert_llama_3_2_1b_focus.json`

Derived historical expert-evaluation analysis artifact.

Top-level keys: `method`, `expert_results`, `student_results`, `interpretation_rule`

### `results/final_retrieval_results_summary.json`

Released reproduction artifact.

Top-level keys: `annotation`, `metric_interpretation`, `primary_findings`, `interpretive_limits`

### `results/generation_and_embedding_cost_audit.json`

Derived generation-baseline accounting artifact.

Top-level keys: `pricing_basis_usd_per_million_tokens`, `historical_generation_baseline`, `revision_embedding_estimates`, `recommended_openai_revision_allowance_usd`, `allowance_excludes`

### `results/generation_baseline_reanalysis.json`

Derived generation-baseline accounting artifact.

Top-level keys: `api_calls`, `queries`, `runs_per_query`, `requested_candidates`, `run_level_unique_parseable_candidate_occurrences`, `globally_unique_parseable_domain_names`, `denominator_definition`, `token_accounting`, `complete_gpt_4o_mini_search_cost`, `wording_requirement`

### `results/historical_rankings_summary.json`

Historical-query or recommendation-list extraction artifact.

Top-level keys: `queries`, `methods`, `final_names_per_query_method`, `all_eight_methods_retained`, `expert_list_order`

### `results/retrieval_bge_open_source_metadata.json`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Top-level keys: `model`, `library`, `documents`, `queries`, `vector_dimensions`, `missing_descriptions`, `missing_description_fallback`, `query_instruction`, `document_truncation`, `vector_source`, `model_load_seconds`, `document_embedding_seconds`, `raw_name_vector_source`, `raw_name_embedding_seconds`, `query_embedding_seconds`, `search_and_sensitivity_seconds`, `paid_api_cost_usd`

### `results/retrieval_bm25_summary.json`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Top-level keys: `conditions`, `queries`, `ranked_depth`, `bm25_parameters`, `tokenization`, `expanded_description_count`, `missing_expanded_descriptions`, `missing_description_fallback`, `timing_seconds`, `index_statistics`

### `results/retrieval_no_input_summary.json`

Derived first-stage retrieval, ablation, or sensitivity artifact.

Top-level keys: `overlap_reference`, `conditions`, `queries`, `bm25`, `bge`, `artifact_sizes_bytes`, `metric_interpretation`
