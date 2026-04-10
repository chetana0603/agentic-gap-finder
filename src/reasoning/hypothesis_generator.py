from __future__ import annotations

from typing import Dict, List


class HypothesisGenerator:
    def generate(self, gaps: List[Dict]) -> List[Dict]:
        outputs = []

        for gap in gaps or []:
            gap_type = gap.get("gap_type", "open_challenge")
            gap_statement = gap.get("gap_statement", "")
            confidence = float(gap.get("confidence", 0.0) or 0.0)

            outputs.append({
                "gap_statement": gap_statement,
                "hypothesis": self._make_hypothesis(gap_type),
                "confidence": round(min(confidence + 0.06, 0.99), 3),
            })

        return outputs

    def _make_hypothesis(self, gap_type: str) -> str:
        if gap_type == "generalization":
            return (
                "A promising future direction is to develop methods that explicitly optimize transfer and "
                "generalization across unseen environments, tasks, and distributions rather than validating only on narrow benchmarks."
            )
        if gap_type == "robustness":
            return (
                "Future work could focus on adaptive learning frameworks that remain stable under non-stationary "
                "conditions, distribution shifts, and changing interaction patterns."
            )
        if gap_type == "scalability":
            return (
                "A strong future direction is to design scalable architectures and training procedures that maintain "
                "performance as environment size, agent count, and interaction complexity increase."
            )
        if gap_type == "sample_efficiency":
            return (
                "A useful future direction is to combine stronger data reuse, offline priors, model-based signals, "
                "or curriculum strategies to improve sample efficiency under realistic training budgets."
            )
        if gap_type == "interpretability":
            return (
                "Future work should incorporate interpretable reasoning, causal diagnostics, or failure-attribution "
                "mechanisms so that learned decisions can be understood, audited, and improved."
            )
        if gap_type == "real_world_validation":
            return (
                "Future work should emphasize deployment-oriented evaluation, including real-world constraints, noisy "
                "observations, and cross-environment testing beyond standard simulation settings."
            )
        if gap_type == "coordination":
            return (
                "A promising direction is to design communication-efficient coordination mechanisms that scale to more "
                "agents without excessive instability or message overhead."
            )
        if gap_type == "benchmark_limitations":
            return (
                "A promising direction is to build broader evaluation protocols that test performance across diverse tasks, "
                "failure modes, unseen environments, and practical constraints."
            )

        return (
            "A promising future direction is to target the recurring unresolved limitation identified across papers "
            "with broader evaluation and stronger evidence of general applicability."
        )