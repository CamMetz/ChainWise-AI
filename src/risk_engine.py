"""
ChainWise AI - Risk assessment and mitigation logic.

Turns the classifier's output (predicted category + class probabilities)
into a risk level (High / Medium / Low) and mitigation recommendations.

Design choices
--------------
1. Transparent, rule-based layer on top of the model. Every risk level
   can be explained with the rule that produced it ("why" field), which
   matters more for a business user than a black-box score.
2. Each category has a base level. Severity cues in the text can move
   the level up or down by at most ONE step, so the category stays the
   main driver and the keyword rules cannot run away.
3. Low model confidence never produces a reassuring answer:
   - if the model is unsure, the case is flagged for human review and
     the more severe of the two most likely categories is used;
   - if the model is very unsure AND the text contains no supply chain
     vocabulary, the input is treated as out of scope (no category).
4. Thresholds (CONFIDENCE_REVIEW, CONFIDENCE_OUT_OF_SCOPE) must be tuned
   on the validation set, never on the independent test set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

CATEGORIES = [
    "Supplier Disruption",       # 0
    "Transportation Delay",      # 1
    "Inventory Shortage",        # 2
    "Demand/Supply Disruption",  # 3
    "No Significant Risk",       # 4
]

LEVELS = ["Low", "Medium", "High"]

# Base risk level per category (index into LEVELS).
# Supplier disruptions sit upstream, are hard to replace quickly and
# usually affect several downstream orders, so they start at High.
BASE_LEVEL = {
    "Supplier Disruption": 2,
    "Transportation Delay": 1,
    "Inventory Shortage": 1,
    "Demand/Supply Disruption": 1,
    "No Significant Risk": 0,
}

# Calibrated on the 83-example validation set (evaluation.ipynb, section 2b,
# run on 6 Dec 2026). DistilBERT V3 gives flat probabilities: top-class
# probability ranges from 0.24 to 0.60 on validation.
# - 0.35 flags about a third of validation cases and catches half of the
#   10 validation errors (0.40 would catch 80% but flag half of all cases).
# - 0.25 is the lowest confidence of any correct validation prediction.
# With only 10 validation errors these choices are approximate.
# Never tune them on the independent test set.
CONFIDENCE_REVIEW = 0.35        # below this: flag for human review
CONFIDENCE_OUT_OF_SCOPE = 0.25  # below this + no domain words: out of scope

# Cues that make an incident more severe.
ESCALATORS = {
    "single or sole source": r"\b(sole|single|only|exclusive)\b.{0,25}\b(supplier|source|vendor|producer|manufacturer)",
    "insolvency or closure": r"\b(bankrupt\w*|insolven\w*|liquidat\w*|clos(e|es|ed|ing)\b.{0,20}(plant|factory|site|business)|shut(s|ting)? down|ceas\w* (trading|operations|production))",
    "recall, contamination or safety": r"\b(recall\w*|contaminat\w*|unsafe|hazard\w*|safety)\b",
    "regulatory or legal block": r"\b(ban(ned)?|sanction\w*|embargo|non-?complian\w*|warning letter|seiz\w*|force majeure)\b",
    "production stopped": r"\b(line|production|plant|factory|assembly)\b.{0,25}\b(stop\w*|halt\w*|down|idle|standstill|suspend\w*)|\b(stop\w*|halt\w*|suspend\w*)\b.{0,25}\b(production|line|assembly)",
    "customers already affected": r"\b(backorder\w*|back-order\w*|cancel\w*|penalt\w*|missed (the )?(deadline|launch|event)|customers? (are )?(waiting|complain\w*)|open orders)\b",
    "long duration": r"\b(\d+\s*(weeks?|months?)|several (weeks|months)|indefinite\w*|until further notice|no (eta|date|estimate))\b",
    "large scale": r"\b(all|entire|whole|every)\b.{0,20}\b(orders?|stock|shipments?|production|network|stores?|sites?)\b|\b([3-9]\d|100)\s?%",
}

# Cues that make an incident less severe.
DE_ESCALATORS = {
    "already resolved": r"\b(resolved|fixed|back to normal|restored|cleared|recovered)\b",
    "within the planned window": r"\bwithin (the )?(window|slot|lead time|sla|tolerance|target)\b|\bno (impact|effect) on\b",
    "backup in place": r"\b(backup|back-up|alternative|second(ary)?|contingency)\b.{0,25}\b(supplier|source|route|carrier|stock|plan)\b|\bsafety stock (covers|is sufficient)\b",
    "short duration": r"\b(\d+\s*(minutes?|mins?|hours?|hrs?)|a few hours|one day|1 day|tomorrow)\b",
    "minor or limited": r"\b(minor|slight\w*|small|limited|isolated|single (box|carton|pallet|unit))\b",
}

# Vocabulary used only to decide whether an unsure prediction is
# simply not about supply chains at all.
DOMAIN_WORDS = re.compile(
    r"\b(supplier|vendor|shipment|shipping|deliver\w*|order\w*|stock|inventory|warehouse|"
    r"truck|carrier|freight|cargo|container|port|customs|logistic\w*|demand|forecast|"
    r"production|factory|plant|component|material|pallet|sku|purchase|procurement|"
    r"lead time|dispatch|transport\w*|courier|shortage|delay\w*)\b",
    re.IGNORECASE,
)

MITIGATIONS = {
    "Supplier Disruption": {
        "High": [
            "Contact the supplier today to confirm scope, affected orders and a recovery date in writing.",
            "Activate qualified alternative suppliers or spot-buy for the affected items.",
            "Check stock cover for the affected items and prioritise allocation to critical customers.",
            "Escalate to procurement management and review contract clauses (penalties, force majeure).",
        ],
        "Medium": [
            "Ask the supplier for a recovery plan and revised delivery dates.",
            "Check how many days of stock cover remain for the affected items.",
            "Pre-qualify a backup source in case the situation gets worse.",
        ],
        "Low": [
            "Log the event in the supplier performance record.",
            "Monitor the supplier's next deliveries.",
        ],
    },
    "Transportation Delay": {
        "High": [
            "Get a confirmed new ETA from the carrier and inform affected customers proactively.",
            "Rebook on an alternative mode or route (e.g. road instead of rail, air for urgent items).",
            "Use local stock or another warehouse to cover urgent orders in the meantime.",
        ],
        "Medium": [
            "Confirm the revised ETA with the carrier and track the shipment daily.",
            "Inform customers whose delivery dates are affected.",
            "Check whether an alternative carrier or route is faster.",
        ],
        "Low": [
            "Monitor the shipment until delivery.",
            "Record the delay in carrier performance tracking.",
        ],
    },
    "Inventory Shortage": {
        "High": [
            "Place an emergency replenishment order and expedite it.",
            "Transfer stock from other sites or warehouses where available.",
            "Allocate remaining stock to priority customers and communicate new dates to others.",
            "Investigate the root cause (forecast error, record inaccuracy, missed reorder).",
        ],
        "Medium": [
            "Trigger replenishment and check open orders against available stock.",
            "Run a cycle count to confirm the real stock level.",
            "Review the reorder point and safety stock for this item.",
        ],
        "Low": [
            "Keep the item on a watch list until replenishment arrives.",
            "Check that the reorder point is still appropriate.",
        ],
    },
    "Demand/Supply Disruption": {
        "High": [
            "Hold an urgent sales and operations planning (S&OP) review to rebalance supply and demand.",
            "Adjust production plans and secure extra capacity or materials (or slow production if demand fell).",
            "Introduce allocation rules for constrained items and inform key customers.",
        ],
        "Medium": [
            "Update the demand forecast with the latest signals.",
            "Adjust purchase orders and production schedules for the coming weeks.",
            "Review safety stock levels for the affected product family.",
        ],
        "Low": [
            "Monitor demand and market indicators at the next planning cycle.",
        ],
    },
    "No Significant Risk": {
        "Low": [
            "No action required; continue routine monitoring.",
        ],
        "Medium": [
            "No disruption identified, but severity cues were found: a planner should take a quick look.",
        ],
        "High": [
            "No disruption identified, but severity cues were found: a planner should take a quick look.",
        ],
    },
}


@dataclass
class RiskAssessment:
    category: str | None
    confidence: float
    risk_level: str | None
    needs_review: bool
    out_of_scope: bool
    why: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _matched(rules: dict[str, str], text: str) -> list[str]:
    return [name for name, pattern in rules.items() if re.search(pattern, text, re.IGNORECASE)]


def assess_risk(text: str, probabilities: dict[str, float]) -> RiskAssessment:
    """
    text           incident description
    probabilities  {category name: probability} from the classifier (softmax)
    """
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_p = ranked[0]
    second_label, second_p = ranked[1] if len(ranked) > 1 else (None, 0.0)
    why: list[str] = []

    # 1. Out of scope: very unsure and nothing supply-chain related in the text.
    if top_p < CONFIDENCE_OUT_OF_SCOPE and not DOMAIN_WORDS.search(text):
        return RiskAssessment(
            category=None,
            confidence=round(top_p, 3),
            risk_level=None,
            needs_review=True,
            out_of_scope=True,
            why=["The text does not look like a supply chain incident and the model is not confident."],
            recommendations=["Please describe a supply chain event (supplier, transport, stock or demand)."],
        )

    # 2. Base level from the category.
    category = top_label
    level = BASE_LEVEL[category]
    why.append(f"Predicted category '{category}' ({top_p:.0%}) starts at {LEVELS[level]} risk.")

    # 3. Low confidence: be conservative.
    needs_review = top_p < CONFIDENCE_REVIEW
    if needs_review:
        why.append(
            f"Model confidence is below {CONFIDENCE_REVIEW:.0%}; second most likely category is "
            f"'{second_label}' ({second_p:.0%}). Flagged for human review."
        )
        if second_label is not None and BASE_LEVEL[second_label] > level:
            level = BASE_LEVEL[second_label]
            why.append(f"Using the more severe of the two candidate categories ({LEVELS[level]}).")

    # 4. Severity cues in the text: at most one step up or down.
    up = _matched(ESCALATORS, text)
    down = _matched(DE_ESCALATORS, text)
    shift = (1 if up else 0) - (1 if down else 0)
    if up:
        why.append("Severity cues found: " + ", ".join(up) + ".")
    if down:
        why.append("Mitigating cues found: " + ", ".join(down) + ".")

    if category == "No Significant Risk":
        # Never escalate a 'no risk' prediction silently: ask for a look instead.
        if up and not down:
            needs_review = True
            level = max(level, 1)
            why.append("Severity cues contradict 'No Significant Risk': raised to Medium and flagged for review.")
    else:
        new_level = min(max(level + shift, 0), 2)
        if new_level != level:
            why.append(f"Risk level adjusted from {LEVELS[level]} to {LEVELS[new_level]}.")
        level = new_level

    risk_level = LEVELS[level]
    return RiskAssessment(
        category=category,
        confidence=round(top_p, 3),
        risk_level=risk_level,
        needs_review=needs_review,
        out_of_scope=False,
        why=why,
        recommendations=MITIGATIONS[category][risk_level],
    )


if __name__ == "__main__":
    demo = {
        "Supplier Disruption": 0.91, "Transportation Delay": 0.03, "Inventory Shortage": 0.03,
        "Demand/Supply Disruption": 0.02, "No Significant Risk": 0.01,
    }
    r = assess_risk("Our sole supplier of resin has filed for bankruptcy.", demo)
    print(r.to_dict())
