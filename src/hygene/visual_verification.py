"""Visual convergence verification using Claude vision API."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from hygene import convergence_types


def encode_image(image_path: Path) -> str:
    """Encode image to base64 string.

    Args:
        image_path: Path to image file

    Returns:
        Base64 encoded string
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def visual_convergence_check(
    plot_path: Path,
    species_metrics: dict[str, convergence_types.SpeciesConvergenceMetrics],
    species_labels: list[str],
    statistical_status: str,
    statistical_score: float,
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
) -> str:
    """Use Claude vision API to visually assess convergence.

    Args:
        plot_path: Path to the convergence plot
        species_metrics: Typed metrics for each species
        species_labels: Labels for species (e.g., ["Electrons", "Ions"])
        statistical_status: Statistical convergence status
        statistical_score: Statistical convergence score
        field_importance: Mapping of field names to importance levels.

    Returns:
        AI-generated visual assessment summary
    """
    # Check for API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return (
            "\n⚠️  Visual verification skipped: ANTHROPIC_API_KEY not found in "
            "environment.\n"
            "   Set the API key to enable AI visual analysis.\n"
        )

    # Import anthropic here (optional dependency)
    try:
        import anthropic
    except ImportError:
        return (
            "\n⚠️  Visual verification skipped: 'anthropic' package not installed.\n"
            "   Install with: pip install anthropic\n"
        )

    # Encode image
    try:
        image_data = encode_image(plot_path)
    except Exception as e:
        return f"\n⚠️  Visual verification failed: Could not read plot image: {e}\n"

    # Resolve field importance
    if field_importance is None:
        from hygene.convergence_settings import ConvergenceSettings

        field_importance = ConvergenceSettings().field_importance

    # Build statistical summary for all expert-tracked fields
    expert_fields = list(field_importance.keys())

    # Group by importance
    critical_fields = [
        f
        for f in expert_fields
        if field_importance.get(f) == convergence_types.FieldImportance.CRITICAL
    ]
    nice_to_have_fields = [
        f
        for f in expert_fields
        if field_importance.get(f) == convergence_types.FieldImportance.NICE_TO_HAVE
    ]

    statistical_summary: list[str] = []
    for species_key, species_label in zip(species_metrics.keys(), species_labels):
        species = species_metrics[species_key]
        statistical_summary.append(f"\n{species_label}:")

        # Critical fields
        if critical_fields:
            statistical_summary.append("  CRITICAL fields (must converge):")
            for field_name in critical_fields:
                metrics = getattr(species, field_name, None)
                if metrics is not None:
                    stat_str = "✓" if metrics.is_stationary else "✗"
                    corr_str = "✓" if metrics.has_enough_correlation_times else "✗"
                    stab_str = "✓" if metrics.is_statistically_stable else "✗"
                    rel_std = metrics.relative_std * 100
                    n_corr_times = metrics.n_correlation_times
                    statistical_summary.append(
                        f"    • {field_name}:"
                        f" Stationary={stat_str},"
                        f" CorrTimes={corr_str} ({n_corr_times}/10),"
                        f" StatStable={stab_str} ({rel_std:.1f}%)"
                    )

        # Nice-to-have fields
        if nice_to_have_fields:
            statistical_summary.append(
                "  NICE-TO-HAVE fields (good but not essential):"
            )
            for field_name in nice_to_have_fields:
                metrics = getattr(species, field_name, None)
                if metrics is not None:
                    stat_str = "✓" if metrics.is_stationary else "✗"
                    corr_str = "✓" if metrics.has_enough_correlation_times else "✗"
                    stab_str = "✓" if metrics.is_statistically_stable else "✗"
                    rel_std = metrics.relative_std * 100
                    n_corr_times = metrics.n_correlation_times
                    statistical_summary.append(
                        f"    • {field_name}:"
                        f" Stationary={stat_str},"
                        f" CorrTimes={corr_str} ({n_corr_times}/10),"
                        f" StatStable={stab_str} ({rel_std:.1f}%)"
                    )

    stat_summary_text = "\n".join(statistical_summary)

    # Build prompt
    species_str = ", ".join(species_labels)
    prompt = f"""You are analyzing a GENE plasma turbulence simulation convergence plot.

The plot shows time evolution of 10 fields (rows) for {len(species_labels)} species
(columns: {species_str}).

EXPERT-TRACKED FIELDS:
CRITICAL (must converge for reliable predictions):
- Row 5: electrostatic_particle_flux
- Row 7: electrostatic_heat_flux

NICE-TO-HAVE (good but not essential):
- Row 2: squared_parallel_velocity_fluctuations
- Row 3: squared_parallel_temperature_fluctuations
- Row 4: squared_perpendicular_temperature_fluctuations

STATISTICAL TEST RESULTS:
- Overall Status: {statistical_status}
- Overall Score: {statistical_score:.1%}
{stat_summary_text}

YOUR TASK:
1. Visually inspect ALL expert-tracked fields (rows 2,3,4,5,7) for both species
2. Assess if they look converged (stationary oscillations after initial transient)
3. Focus primarily on CRITICAL fields, but also comment on nice-to-have fields
4. Compare your visual assessment with the statistical tests
5. Provide a brief summary (4-6 sentences) covering:
   - Whether CRITICAL fields look converged to you (most important)
   - Status of nice-to-have fields
   - Any concerns you see (trends, non-stationarity, excessive noise)
   - Agreement/disagreement with statistical assessment
   - Overall recommendation

Keep your response concise but cover all expert-tracked fields.
"""

    # Call Claude API
    try:
        client = anthropic.Anthropic(api_key=api_key)

        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        # Extract text response
        ai_summary = message.content[0].text  # type: ignore[union-attr]

        sep = "=" * 100
        return f"\n{sep}\nAI VISUAL VERIFICATION\n{sep}\n{ai_summary}\n{sep}\n"

    except Exception as e:
        return f"\n⚠️  Visual verification failed: {e}\n"


def print_visual_summary(visual_summary: str) -> None:
    """Print the visual verification summary.

    Args:
        visual_summary: The AI-generated summary
    """
    print(visual_summary)
