"""Study identifiers for optional source-aware ranking in the interactive viewer."""
import re

from .evidence_retrieval import Retriever


# Only explicit study identifiers restrict ranking. Cross-study questions keep all candidates.
SOURCES = (
    (r"\b(mfred|manhattan|390[ -]+apartments?)\b", {"mfred_forecast", "mfred_procurement", "mfred_registers", "quanto_covariance", "mfred_scaling", "mfred_mint", "weather_soft_hinges", "chronos_finetune", "enrollment_equity"}),
    (r"\b(ladpu|los alamos|new mexico)\b", {"losalamos_meters", "chronos_crossover"}),
    (r"\b(con ed(?:ison)?|ZIPs?|NYSERDA|utility energy registry)\b", {"registry", "registry_scope", "registry_2026"}),
    (r"\b(grid operator|NYISO(?:'s)? (?:public|forecast)|zonal|zone j (?:load|demand)|grid (?:load|forecast))\b",
     {"grid2026", "operator_ci", "gridcost", "spread", "neuralgrid", "hardware", "missingprice", "multizone_gat", "quanto_covariance"}),
    (r"\b(stratif(?:y|ied|ication|ying)|sampling (?:strategy|design|scheme)|representative sample)\b", {"housing_sampling"}),
    (r"\b(250[ -]+(?:model(?:ed)?[ -]+)?(?:homes?|dwellings?|apartments?)|paired weather years)\b",
     {"pairedyears", "replication250", "housing_neural"}),
    (r"\b(citywide|12,?854|full[ -]cohort)\b",
     {"fullcohort", "citycost", "citypeak", "citybills", "housing_sampling", "bilevel_clock", "thermal_2r2c", "cluster_rebound", "bill_protection", "enrollment_equity", "cuda_panel", "cuda_schedules"}),
    (r"\b(primary (?:study|experiment|cohort)|original 100[ -](?:homes?|dwellings?)|original pricing)\b",
     {"accuracy", "procurement", "peak", "margin", "rebates", "flex", "cohort", "timeline",
      "groups", "clock", "fallback", "tariff100", "tariffbills", "tailrisk", "cooling", "ramp", "intervals"}),
)
SOURCES = [(re.compile(pattern, re.I), ids) for pattern, ids in SOURCES]


def source_ids(question):
    groups = [ids for pattern, ids in SOURCES if pattern.search(question)]
    if len(groups) != 1:
        return None
    ids = groups[0]
    if "registry_2026" in ids and re.search(r"\b2026\b", question):
        return {"registry_2026"}
    return ids


class StudyRetriever(Retriever):
    def rank(self, question):
        return self.ranked(self.scores(question, self.mode), self.mode, source_ids(question))
