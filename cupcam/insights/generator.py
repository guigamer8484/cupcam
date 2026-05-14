from __future__ import annotations

from sqlite3 import Row


class InsightGenerator:
    """Produces simple automatic classroom-level insights."""

    def generate(self, metrics: list[Row], alerts: list[Row]) -> list[str]:
        if not metrics:
            return ["Nao houve metricas suficientes para gerar analise da aula."]

        engagement = [float(row["engagement"]) for row in metrics]
        movement = [float(row["movement_score"]) for row in metrics]
        first_third, middle_third, final_third = self._split_thirds(engagement)

        insights: list[str] = []
        section_scores = {
            "inicio": self._average(first_third),
            "meio": self._average(middle_third),
            "final": self._average(final_third),
        }
        best_section = max(section_scores, key=section_scores.get)
        worst_section = min(section_scores, key=section_scores.get)

        insights.append(f"A turma apresentou maior atencao no {best_section} da aula.")
        if section_scores[best_section] - section_scores[worst_section] >= 12:
            insights.append(f"Houve menor engajamento no {worst_section} da aula.")

        if alerts:
            insights.append("Foram detectadas quedas relevantes de engajamento durante a aula.")
        else:
            insights.append("Nao houve queda de engajamento suficiente para emitir alerta.")

        if self._average(final_third) + 8 < self._average(first_third):
            insights.append("O engajamento estimado caiu do inicio para o final da aula.")
        elif self._average(final_third) > self._average(first_third) + 8:
            insights.append("O engajamento estimado aumentou ao longo da aula.")

        movement_first, _, movement_final = self._split_thirds(movement)
        if self._average(movement_final) > self._average(movement_first) + 0.08:
            insights.append("A movimentacao coletiva aumentou no final da aula.")

        average_engagement = self._average(engagement)
        insights.append(f"Engajamento medio estimado da aula: {average_engagement:.1f}%.")
        return insights

    def _split_thirds(self, values: list[float]) -> tuple[list[float], list[float], list[float]]:
        if len(values) < 3:
            return values, values, values
        size = max(1, len(values) // 3)
        return values[:size], values[size : size * 2], values[size * 2 :]

    def _average(self, values: list[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)
