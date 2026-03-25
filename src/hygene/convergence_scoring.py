"""Domain-expert scoring for GENE convergence assessment.

This module implements the weighted scoring logic. It is intentionally free of default
values — all defaults (field importance, weights, thresholds) live on
``ConvergenceSettings`` so that physicists see every tunable in one place.
"""

from hygene.convergence_types import (
    ConvergenceStatus,
    FieldConvergenceMetrics,
    FieldImportance,
    FieldWeights,
    SpeciesConvergenceMetrics,
)


def compute_field_score(metrics: FieldConvergenceMetrics) -> float:
    """Compute a 0-1 score for a single field based on convergence criteria.

    Args:
        metrics: Typed convergence metrics for the field

    Returns:
        Score between 0 (all tests failed) and 1 (all tests passed)
    """
    passed_tests = sum(
        [
            metrics.is_stationary,
            metrics.has_enough_correlation_times,
            metrics.is_statistically_stable,
        ]
    )
    return passed_tests / 3.0


def compute_weighted_convergence_score(
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    field_importance: dict[str, FieldImportance],
    weights: FieldWeights,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Compute weighted convergence score based on field importance.

    Args:
        species_metrics: Mapping of species key to typed species metrics
        field_importance: Mapping of field names to importance levels
        weights: Field weights configuration

    Returns:
        Tuple of (overall_score, detailed_scores)
        - overall_score: Weighted score between 0 and 1
        - detailed_scores: Nested dict: species_key -> field_name -> score
    """

    # Map importance to weight
    importance_to_weight = {
        FieldImportance.CRITICAL: weights.critical_weight,
        FieldImportance.NICE_TO_HAVE: weights.nice_to_have_weight,
    }

    total_weighted_score = 0.0
    total_weight = 0.0
    detailed_scores: dict[str, dict[str, float]] = {}

    # Compute scores for each species and field
    for species_key, species in species_metrics.items():
        detailed_scores[species_key] = {}

        for field_name, metrics in species.iter_fields():
            # Skip fields not in the importance map (not checked by experts)
            if field_name not in field_importance:
                continue

            # Compute field score (0-1)
            field_score = compute_field_score(metrics)

            detailed_scores[species_key][field_name] = field_score

            # Get importance and weight for this field
            importance = field_importance[field_name]
            weight = importance_to_weight[importance]

            # Accumulate weighted score
            total_weighted_score += field_score * weight
            total_weight += weight

    # Normalize to 0-1 scale
    overall_score = total_weighted_score / total_weight if total_weight > 0 else 0.0

    return overall_score, detailed_scores


def assess_convergence_with_scoring(
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    field_importance: dict[str, FieldImportance],
    weights: FieldWeights,
    converged_threshold: float,
    uncertain_threshold: float,
) -> tuple[ConvergenceStatus, float, dict[str, dict[str, float]]]:
    """Assess convergence using domain-expert weighted scoring.

    Args:
        species_metrics: Mapping of species key to typed species metrics
        field_importance: Mapping of field names to importance levels
        weights: Field weights configuration
        converged_threshold: Score threshold for overall CONVERGED status
        uncertain_threshold: Score below this is NOT_CONVERGED

    Returns:
        Tuple of (status, overall_score, detailed_scores)
        - status: ConvergenceStatus based on score thresholds
        - overall_score: Weighted score between 0 and 1
        - detailed_scores: Nested dict: species_key -> field_name -> score
    """
    # Compute weighted score
    overall_score, detailed_scores = compute_weighted_convergence_score(
        species_metrics, field_importance, weights
    )

    # Determine status based on thresholds
    if overall_score >= converged_threshold:
        status = ConvergenceStatus.CONVERGED
    elif overall_score < uncertain_threshold:
        status = ConvergenceStatus.NOT_CONVERGED
    else:
        status = ConvergenceStatus.UNCERTAIN

    return status, overall_score, detailed_scores


def print_scoring_report(
    overall_score: float,
    detailed_scores: dict[str, dict[str, float]],
    field_importance: dict[str, FieldImportance],
    weights: FieldWeights,
    converged_threshold: float,
    uncertain_threshold: float,
    species_metrics: dict[str, SpeciesConvergenceMetrics] | None = None,
    min_correlation_times: int = 10,
) -> None:
    """Print a detailed scoring report.

    Args:
        overall_score: Overall weighted convergence score (0-1)
        detailed_scores: Nested dict: species_key -> field_name -> score
        field_importance: Mapping of field names to importance levels
        weights: Field weights configuration
        converged_threshold: Score threshold for overall CONVERGED status
        uncertain_threshold: Score below this is NOT_CONVERGED
        species_metrics: Typed species metrics for detailed test results
        min_correlation_times: Threshold used for autocorrelation test
    """

    print("\n" + "=" * 100)
    print("WEIGHTED CONVERGENCE SCORING REPORT")
    print("=" * 100)
    print(f"\nOverall Weighted Score: {overall_score:.2%}")
    print("\nConvergence Thresholds:")
    print(f"  • CONVERGED:     Score ≥ {converged_threshold:.0%}")
    print(
        f"  • UNCERTAIN:     {uncertain_threshold:.0%} ≤ Score < "
        f"{converged_threshold:.0%}"
    )
    print(f"  • NOT_CONVERGED: Score < {uncertain_threshold:.0%}")
    print("\n" + "-" * 100)

    species_keys = list(detailed_scores.keys())

    # Derive species labels from typed metrics or fall back to key names
    species_labels: list[str]
    if species_metrics is not None:
        species_labels = [
            species_metrics[k].species_label
            if k in species_metrics
            else k.replace("_", " ").title()
            for k in species_keys
        ]
    else:
        species_labels = [key.replace("_", " ").title() for key in species_keys]

    # Group fields by importance
    critical_fields: list[str] = []
    nice_to_have_fields: list[str] = []

    for field_scores in detailed_scores.values():
        for field_name in field_scores:
            importance = field_importance.get(field_name, FieldImportance.NICE_TO_HAVE)
            if importance == FieldImportance.CRITICAL:
                critical_fields.append(field_name)
            else:
                nice_to_have_fields.append(field_name)

    # Remove duplicates
    critical_fields = sorted(set(critical_fields))
    nice_to_have_fields = sorted(set(nice_to_have_fields))

    # Map importance to weight
    importance_to_weight = {
        FieldImportance.CRITICAL: weights.critical_weight,
        FieldImportance.NICE_TO_HAVE: weights.nice_to_have_weight,
    }

    # Print by species
    for species_key, species_label in zip(species_keys, species_labels):
        field_scores = detailed_scores[species_key]

        print(f"\n{species_label.upper()}")
        print("-" * 100)
        print(
            f"{'Field':<45} {'Stationary':<15} {'Corr Times':<15} {'Stat Stable':<15}"
            f" {'Score':<10}"
        )
        print("-" * 100)

        # Print fields grouped by importance
        for importance_level, fields_list in [
            (FieldImportance.CRITICAL, critical_fields),
            (FieldImportance.NICE_TO_HAVE, nice_to_have_fields),
        ]:
            if not fields_list:
                continue

            # Print importance header
            importance_name = importance_level.value.upper().replace("_", "-")
            weight_value = importance_to_weight[importance_level]
            print(f"\n[{importance_name} - Weight: {weight_value:.1f}]")

            for field_name in fields_list:
                if field_name not in field_scores:
                    continue

                score = field_scores[field_name]

                # Get test results from typed metrics
                tests_passed = 0
                stationary_str = "---"
                corr_str = "---"
                stable_str = "---"

                if species_metrics and species_key in species_metrics:
                    field_metrics: FieldConvergenceMetrics | None = getattr(
                        species_metrics[species_key], field_name, None
                    )
                    if field_metrics is not None:
                        stationary_str = (
                            "✓ Yes" if field_metrics.is_stationary else "✗ No"
                        )

                        if field_metrics.has_enough_correlation_times:
                            corr_str = (
                                f"✓ {field_metrics.n_correlation_times}/"
                                f"{min_correlation_times}"
                            )
                        else:
                            corr_str = (
                                f"✗ {field_metrics.n_correlation_times}/"
                                f"{min_correlation_times}"
                            )

                        rel_std_pct = field_metrics.relative_std * 100
                        if field_metrics.is_statistically_stable:
                            stable_str = f"✓ {rel_std_pct:.1f}%"
                        else:
                            stable_str = f"✗ {rel_std_pct:.1f}%"

                        tests_passed = sum(
                            [
                                field_metrics.is_stationary,
                                field_metrics.has_enough_correlation_times,
                                field_metrics.is_statistically_stable,
                            ]
                        )

                print(
                    f"  {field_name:<45} {stationary_str:<15} {corr_str:<15} "
                    f"{stable_str:<15}"
                    f"{score:.0%} ({tests_passed}/3)"
                )

    print("\n" + "=" * 100)
