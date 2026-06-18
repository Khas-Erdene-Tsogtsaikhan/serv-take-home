"""SSR-inspired cold-start upsell recommendations for Serv drive-thru orders.

The script supports two modes:

1. Synthetic batch mode for the take-home assignment:
   python serv_ssr_upsell.py --mode synthetic

2. Single live-order scoring mode for integration-style demos:
   python serv_ssr_upsell.py --mode score --input examples/sample_live_order.json

No external APIs are used. In production, the heuristic scoring layer could be
replaced or blended with embeddings and calibrated against real acceptance data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

OUTPUT_DIR = Path("outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"
EXAMPLES_DIR = Path("examples")
MPL_CONFIG_DIR = OUTPUT_DIR / "matplotlib_cache"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.set_loglevel("error")

import matplotlib.pyplot as plt


# data shapes used by the batch demo and the live-order scoring path

@dataclass(frozen=True)
class CustomerProfile:
    """Synthetic customer profile used only for cold-start batch simulation."""

    customer_id: str
    segment: str
    visit_time: str
    usual_order: str
    dietary_preference_notes: str
    price_sensitivity: str
    context: str


@dataclass(frozen=True)
class OrderContext:
    """Input contract Serv could map POS or drive-thru state into later."""

    order_id: str
    store_id: str
    timestamp: str
    visit_time: str
    order_channel: str
    cart_items: list[str]
    available_upsells: list[str]
    customer_segment: str | None
    party_size: int
    returning_customer: bool


@dataclass(frozen=True)
class UpsellItem:
    """Menu metadata used by the local scoring approximation."""

    name: str
    meal_fit: tuple[str, ...]
    price_tier: str
    cart_pairings: tuple[str, ...]
    persona_keywords: tuple[str, ...]
    dietary_positive: tuple[str, ...]
    dietary_negative: tuple[str, ...]


@dataclass(frozen=True)
class UpsellRecommendation:
    """Output contract returned by the scorer for a single order."""

    order_id: str
    recommended_item: str
    intent_score: float
    rank: int
    reason: str
    scoring_signals: dict[str, float]


@dataclass(frozen=True)
class ScoreResult:
    """Full scoring output for one synthetic customer/item pair."""

    customer_id: str
    segment: str
    upsell_item: str
    purchase_reaction: str
    intent_score: float
    anchor_statement: str


@dataclass(frozen=True)
class RecommendationResult:
    """Top-three ranked recommendation output for one synthetic customer."""

    customer_id: str
    segment: str
    visit_time: str
    top_1_item: str
    top_1_score: float
    top_2_item: str
    top_2_score: float
    top_3_item: str
    top_3_score: float
    reasoning: str


ANCHORS: dict[float, str] = {
    0.0: "I would definitely not buy this.",
    0.25: "I would probably not buy this.",
    0.5: "I might consider buying this.",
    0.75: "I would probably buy this.",
    1.0: "I would definitely buy this.",
}


# synthetic profiles for the cold-start batch demo

def generate_synthetic_customers() -> list[CustomerProfile]:
    """Create 25 realistic synthetic customer profiles."""

    return [
        CustomerProfile("C001", "health-conscious regular", "morning", "black coffee", "low sugar, prefers lighter protein options", "medium", "commuting before work"),
        CustomerProfile("C002", "budget-focused student", "late night", "small fries and soda", "no strict dietary notes", "high", "student late-night snack"),
        CustomerProfile("C003", "busy parent", "morning", "large coffee and kids' breakfast items", "family order, mix of sweet and savory", "medium", "school drop-off with children"),
        CustomerProfile("C004", "construction worker", "lunch", "double burger combo", "high-calorie meal, prefers filling food", "low", "worker lunch break"),
        CustomerProfile("C005", "office commuter", "morning", "iced latte", "likes caffeine and quick handheld food", "medium", "commuting to downtown office"),
        CustomerProfile("C006", "fitness-minded commuter", "morning", "unsweetened tea", "high protein, avoids fried sides", "medium", "post-gym commute"),
        CustomerProfile("C007", "value-menu loyalist", "lunch", "value burger and water", "avoids premium add-ons", "high", "quick solo lunch on a budget"),
        CustomerProfile("C008", "sweet-treat impulse buyer", "afternoon", "vanilla iced coffee", "enjoys desserts and snacks", "low", "afternoon energy dip"),
        CustomerProfile("C009", "night-shift nurse", "late night", "hot coffee", "needs caffeine, prefers easy-to-eat items", "medium", "break during night shift"),
        CustomerProfile("C010", "vegetarian-leaning regular", "lunch", "side salad and iced tea", "avoids meat when possible, prefers lighter items", "medium", "short lunch break"),
        CustomerProfile("C011", "breakfast sandwich loyalist", "morning", "sausage biscuit", "likes savory breakfast", "low", "routine drive-thru breakfast"),
        CustomerProfile("C012", "delivery driver", "afternoon", "black coffee and fries", "needs portable snacks", "high", "between delivery runs"),
        CustomerProfile("C013", "family dinner buyer", "lunch", "multiple burger meals", "ordering for adults and kids", "medium", "family order during errands"),
        CustomerProfile("C014", "low-carb customer", "lunch", "grilled chicken without bun", "low carb, avoids cookies and starchy sides", "medium", "lunch after appointment"),
        CustomerProfile("C015", "college athlete", "afternoon", "chicken sandwich", "high protein, large appetite", "low", "after practice snack"),
        CustomerProfile("C016", "coffee-only regular", "morning", "large black coffee", "rarely adds food", "high", "fast commute with exact routine"),
        CustomerProfile("C017", "remote worker", "afternoon", "cold brew", "likes small treats with coffee", "medium", "coffee run between meetings"),
        CustomerProfile("C018", "road-trip traveler", "morning", "breakfast combo", "open to convenient add-ons", "low", "long drive stop"),
        CustomerProfile("C019", "teen snack buyer", "late night", "milkshake", "likes sweet items, limited budget", "high", "late-night hangout"),
        CustomerProfile("C020", "health-conscious parent", "lunch", "grilled chicken wrap", "balanced meal, avoids fried sides", "medium", "quick parent lunch"),
        CustomerProfile("C021", "early shift worker", "morning", "hot coffee and hash browns", "needs filling breakfast", "low", "before early warehouse shift"),
        CustomerProfile("C022", "dessert add-on fan", "lunch", "cheeseburger combo", "often adds dessert", "low", "casual lunch treat"),
        CustomerProfile("C023", "price-sensitive senior", "morning", "senior coffee", "small portions, predictable order", "high", "morning routine stop"),
        CustomerProfile("C024", "plant-forward student", "lunch", "iced tea and small salad", "prefers vegetarian or lighter choices", "high", "campus lunch break"),
        CustomerProfile("C025", "late-night gamer", "late night", "spicy chicken sandwich", "likes indulgent snacks and caffeine", "medium", "late-night snack run"),
    ]


# menu items and the small bits of metadata the scorer needs

def define_upsell_items() -> list[UpsellItem]:
    """Define the five candidate upsell items and lightweight metadata."""

    return [
        UpsellItem(
            "iced coffee",
            ("morning", "afternoon", "late night"),
            "medium",
            ("coffee", "latte", "cold brew", "tea", "sandwich"),
            ("coffee", "caffeine", "commuter", "nurse", "gamer", "driver"),
            ("caffeine",),
            ("low sugar", "unsweetened"),
        ),
        UpsellItem(
            "hash browns",
            ("morning",),
            "low",
            ("coffee", "breakfast", "biscuit", "sandwich"),
            ("breakfast", "parent", "early", "filling", "worker", "traveler"),
            ("value", "savory"),
            ("low carb", "avoids fried", "fitness", "health-conscious"),
        ),
        UpsellItem(
            "cookie",
            ("lunch", "afternoon", "late night"),
            "low",
            ("coffee", "burger", "fries", "milkshake", "kids"),
            ("sweet", "dessert", "student", "teen", "family", "treat"),
            ("sweet", "snack"),
            ("low sugar", "low carb", "fitness"),
        ),
        UpsellItem(
            "protein wrap",
            ("morning", "lunch", "afternoon"),
            "medium",
            ("coffee", "tea", "salad", "grilled chicken"),
            ("health", "fitness", "athlete", "balanced", "vegetarian", "parent"),
            ("protein", "lighter", "balanced", "vegetarian"),
            ("dessert", "burger combo"),
        ),
        UpsellItem(
            "breakfast sandwich",
            ("morning",),
            "medium",
            ("coffee", "hash browns", "breakfast"),
            ("breakfast", "commuter", "worker", "traveler", "early"),
            ("filling", "savory"),
            ("vegetarian", "low carb", "rarely adds food", "health-conscious"),
        ),
    ]


# adapter layer for a live order payload

def normalize_order(raw_order: dict[str, Any]) -> OrderContext:
    """Normalize a raw JSON/CSV-like order into the OrderContext contract."""

    required = [
        "order_id",
        "store_id",
        "timestamp",
        "visit_time",
        "order_channel",
        "cart_items",
        "available_upsells",
        "party_size",
        "returning_customer",
    ]
    missing = [field for field in required if field not in raw_order]
    if missing:
        raise ValueError(f"Missing required order fields: {', '.join(missing)}")

    return OrderContext(
        order_id=str(raw_order["order_id"]),
        store_id=str(raw_order["store_id"]),
        timestamp=str(raw_order["timestamp"]),
        visit_time=str(raw_order["visit_time"]).lower(),
        order_channel=str(raw_order["order_channel"]).lower(),
        cart_items=normalize_list(raw_order["cart_items"]),
        available_upsells=normalize_list(raw_order["available_upsells"]),
        customer_segment=normalize_optional_string(raw_order.get("customer_segment")),
        party_size=int(raw_order["party_size"]),
        returning_customer=parse_bool(raw_order["returning_customer"]),
    )


def score_order_context(order: OrderContext) -> list[UpsellRecommendation]:
    """Score available upsells for one normalized order context."""

    catalog = {item.name: item for item in define_upsell_items()}
    recommendations: list[UpsellRecommendation] = []

    for item_name in order.available_upsells:
        item = catalog.get(item_name.lower())
        if item is None:
            continue
        signals = calculate_scoring_signals(order, item)
        score = round(sum(signals.values()) / len(signals), 2)
        recommendations.append(
            UpsellRecommendation(
                order_id=order.order_id,
                recommended_item=item.name,
                intent_score=score,
                rank=0,
                reason=build_order_reason(order, item, signals),
                scoring_signals=signals,
            )
        )

    ranked = sorted(recommendations, key=lambda rec: rec.intent_score, reverse=True)
    return [
        UpsellRecommendation(
            order_id=rec.order_id,
            recommended_item=rec.recommended_item,
            intent_score=rec.intent_score,
            rank=index,
            reason=rec.reason,
            scoring_signals=rec.scoring_signals,
        )
        for index, rec in enumerate(ranked, start=1)
    ]


# scoring logic kept local and easy to explain

def calculate_scoring_signals(order: OrderContext, item: UpsellItem) -> dict[str, float]:
    """Return explainable signal scores from 0.0 to 1.0 for one item."""

    text = order_text(order)
    cart_text = " ".join(order.cart_items).lower()
    price_sensitivity = infer_price_sensitivity(order)

    time_of_day_match = 0.9 if order.visit_time in item.meal_fit else 0.25
    cart_pairing_match = 0.9 if contains_any(cart_text, item.cart_pairings) else 0.45
    persona_match = 0.85 if contains_any(text, item.persona_keywords) else 0.5

    if item.price_tier == "low":
        price_sensitivity_match = {"high": 0.9, "medium": 0.75, "low": 0.65}[
            price_sensitivity
        ]
    else:
        price_sensitivity_match = {"high": 0.45, "medium": 0.7, "low": 0.85}[
            price_sensitivity
        ]

    if contains_any(text, item.dietary_negative):
        dietary_match = 0.25
    elif contains_any(text, item.dietary_positive):
        dietary_match = 0.85
    else:
        dietary_match = 0.6

    basket_expansion_potential = 0.8
    if item.name in cart_text:
        basket_expansion_potential = 0.2
    elif order.party_size > 1 and item.price_tier == "low":
        basket_expansion_potential = 0.95
    elif len(order.cart_items) <= 1:
        basket_expansion_potential = 0.85

    return {
        "time_of_day_match": time_of_day_match,
        "cart_pairing_match": cart_pairing_match,
        "persona_match": persona_match,
        "price_sensitivity_match": price_sensitivity_match,
        "dietary_match": dietary_match,
        "basket_expansion_potential": basket_expansion_potential,
    }


def export_recommendations(
    recommendations: list[UpsellRecommendation], output_stem: str
) -> None:
    """Export live-order recommendations as CSV and JSON."""

    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = []
    for recommendation in recommendations:
        row = asdict(recommendation)
        row["scoring_signals"] = json.dumps(row["scoring_signals"], sort_keys=True)
        rows.append(row)

    write_csv(OUTPUT_DIR / f"{output_stem}.csv", rows)
    with (OUTPUT_DIR / f"{output_stem}.json").open("w", encoding="utf-8") as file:
        json.dump([asdict(rec) for rec in recommendations], file, indent=2)


def customer_to_order_context(customer: CustomerProfile) -> OrderContext:
    """Adapt a synthetic customer profile into the live-order contract."""

    return OrderContext(
        order_id=f"SIM-{customer.customer_id}",
        store_id="SIM-STORE-001",
        timestamp=datetime(2026, 6, 18, 8, 0).isoformat(),
        visit_time=customer.visit_time,
        order_channel="drive_thru",
        cart_items=[customer.usual_order],
        available_upsells=[item.name for item in define_upsell_items()],
        customer_segment=(
            f"{customer.segment}; {customer.dietary_preference_notes}; "
            f"{customer.price_sensitivity} price sensitivity; {customer.context}"
        ),
        party_size=2 if "family" in customer.context or "children" in customer.context else 1,
        returning_customer="regular" in customer.segment or "loyalist" in customer.segment,
    )


def score_customer_upsell_pairs(
    customers: list[CustomerProfile], items: list[UpsellItem]
) -> list[ScoreResult]:
    """Score every synthetic customer against every upsell item."""

    results: list[ScoreResult] = []
    item_names = {item.name for item in items}
    for customer in customers:
        order = customer_to_order_context(customer)
        recommendations = score_order_context(order)
        for recommendation in recommendations:
            if recommendation.recommended_item not in item_names:
                continue
            score = recommendation.intent_score
            _, anchor_statement = nearest_anchor(score)
            item = next(item for item in items if item.name == recommendation.recommended_item)
            results.append(
                ScoreResult(
                    customer_id=customer.customer_id,
                    segment=customer.segment,
                    upsell_item=recommendation.recommended_item,
                    purchase_reaction=reaction_for_score(customer, item, score),
                    intent_score=score,
                    anchor_statement=anchor_statement,
                )
            )
    return results


# ranking for the synthetic customer batch

def rank_upsells_for_customers(
    customers: list[CustomerProfile], scores: list[ScoreResult]
) -> list[RecommendationResult]:
    """Rank top three synthetic upsells and explain the top recommendation."""

    scores_by_customer: dict[str, list[ScoreResult]] = {}
    for score in scores:
        scores_by_customer.setdefault(score.customer_id, []).append(score)

    recommendations: list[RecommendationResult] = []
    for customer in customers:
        ranked = sorted(
            scores_by_customer[customer.customer_id],
            key=lambda result: result.intent_score,
            reverse=True,
        )
        top = ranked[0]
        reasoning = (
            f"{top.upsell_item.title()} is the strongest fit for this "
            f"{customer.visit_time} visit because the customer is a "
            f"{customer.segment}, usually orders {customer.usual_order}, and "
            f"has {customer.price_sensitivity} price sensitivity."
        )
        recommendations.append(
            RecommendationResult(
                customer_id=customer.customer_id,
                segment=customer.segment,
                visit_time=customer.visit_time,
                top_1_item=ranked[0].upsell_item,
                top_1_score=ranked[0].intent_score,
                top_2_item=ranked[1].upsell_item,
                top_2_score=ranked[1].intent_score,
                top_3_item=ranked[2].upsell_item,
                top_3_score=ranked[2].intent_score,
                reasoning=reasoning,
            )
        )
    return recommendations


def nearest_anchor(score: float) -> tuple[float, str]:
    """Map a continuous score to the closest SSR anchor statement."""

    anchor_score = min(ANCHORS, key=lambda anchor: abs(anchor - score))
    return anchor_score, ANCHORS[anchor_score]


def reaction_for_score(customer: CustomerProfile, item: UpsellItem, score: float) -> str:
    """Template a natural-language reaction compatible with the score."""

    if score >= 0.82:
        stance = "I would definitely add"
        rationale = "it fits my order and the moment very well"
    elif score >= 0.68:
        stance = "I would probably add"
        rationale = "it matches what I usually want at this time of day"
    elif score >= 0.48:
        stance = "I might consider"
        rationale = "it is somewhat relevant, but not an automatic choice"
    elif score >= 0.3:
        stance = "I would probably skip"
        rationale = "it does not line up strongly with my usual order"
    else:
        stance = "I would definitely skip"
        rationale = "it conflicts with my preferences or visit context"

    return (
        f"{stance} the {item.name} because {rationale}. "
        f"As a {customer.segment} on a {customer.context}, my usual order is "
        f"{customer.usual_order}."
    )


def build_order_reason(
    order: OrderContext, item: UpsellItem, signals: dict[str, float]
) -> str:
    """Create a short explanation for the ranked live-order recommendation."""

    strengths = sorted(signals.items(), key=lambda pair: pair[1], reverse=True)[:2]
    readable = ", ".join(name.replace("_", " ") for name, _ in strengths)
    segment = order.customer_segment or "unknown segment"
    return (
        f"Recommended item '{item.name}' ranks well for order {order.order_id} because "
        f"{readable} are strong for a {order.visit_time} {order.order_channel} "
        f"order from {segment}."
    )


def infer_price_sensitivity(order: OrderContext) -> str:
    """Infer price sensitivity from known segment text."""

    text = order_text(order)
    if contains_any(text, ("budget", "value", "student", "senior", "price-sensitive")):
        return "high"
    if contains_any(text, ("traveler", "athlete", "construction", "low price sensitivity")):
        return "low"
    return "medium"


def order_text(order: OrderContext) -> str:
    """Combine useful order context into a normalized matching string."""

    return " ".join(
        [
            order.customer_segment or "",
            order.visit_time,
            order.order_channel,
            " ".join(order.cart_items),
        ]
    ).lower()


def contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Check whether any phrase appears in normalized text."""

    return any(phrase in text for phrase in phrases)


def normalize_list(value: Any) -> list[str]:
    """Normalize list-like JSON or CSV values into lowercase strings."""

    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    return [
        item.strip().lower()
        for item in str(value).replace("|", ",").split(",")
        if item.strip()
    ]


def normalize_optional_string(value: Any) -> str | None:
    """Convert empty optional values to None."""

    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def parse_bool(value: Any) -> bool:
    """Parse JSON or CSV boolean values."""

    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


# csv and json output helpers

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dictionaries to a CSV file."""

    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_outputs(
    customers: list[CustomerProfile],
    scores: list[ScoreResult],
    recommendations: list[RecommendationResult],
) -> None:
    """Export synthetic batch CSV and JSON artifacts."""

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    write_csv(
        OUTPUT_DIR / "synthetic_customers.csv",
        [asdict(customer) for customer in customers],
    )
    write_csv(OUTPUT_DIR / "upsell_scores.csv", [asdict(score) for score in scores])
    write_csv(
        OUTPUT_DIR / "top_recommendations.csv",
        [asdict(recommendation) for recommendation in recommendations],
    )

    payload = {
        "customers": [asdict(customer) for customer in customers],
        "scores": [asdict(score) for score in scores],
        "top_recommendations": [
            asdict(recommendation) for recommendation in recommendations
        ],
        "metadata": {
            "customer_count": len(customers),
            "upsell_item_count": len({score.upsell_item for score in scores}),
            "scoring_method": "SSR-inspired scoring with explainable order-context signals",
        },
    }
    with (OUTPUT_DIR / "results.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# charts for quick review of the synthetic batch

def plot_average_intent(scores: list[ScoreResult]) -> None:
    """Save a bar chart of average score by upsell item."""

    items = sorted({score.upsell_item for score in scores})
    averages = [
        mean(score.intent_score for score in scores if score.upsell_item == item)
        for item in items
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(items, averages, color="#2f6f73")
    ax.set_title("Average Intent Score by Upsell Item")
    ax.set_ylabel("Average intent score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "average_intent_by_item.png", dpi=160)
    plt.close(fig)


def plot_segment_heatmap(scores: list[ScoreResult]) -> None:
    """Save a heatmap-style chart of segment-level item compatibility."""

    segments = sorted({score.segment for score in scores})
    items = sorted({score.upsell_item for score in scores})
    matrix = [
        [
            mean(
                score.intent_score
                for score in scores
                if score.segment == segment and score.upsell_item == item
            )
            for item in items
        ]
        for segment in segments
    ]

    fig, ax = plt.subplots(figsize=(9, 11))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_title("Customer Segment vs Upsell Item Intent")
    ax.set_xticks(range(len(items)), items, rotation=25, ha="right")
    ax.set_yticks(range(len(segments)), segments)

    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            ax.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    fig.colorbar(image, ax=ax, label="Average intent score")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "segment_item_heatmap.png", dpi=160)
    plt.close(fig)


def plot_score_distribution(scores: list[ScoreResult]) -> None:
    """Save a distribution chart of all intent scores."""

    values = [score.intent_score for score in scores]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        values,
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01],
        color="#8a5a44",
        edgecolor="white",
    )
    ax.set_title("Distribution of Purchase Intent Scores")
    ax.set_xlabel("Intent score")
    ax.set_ylabel("Customer-item pairs")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "intent_score_distribution.png", dpi=160)
    plt.close(fig)


def create_visualizations(scores: list[ScoreResult]) -> None:
    """Generate all synthetic batch visual artifacts."""

    plot_average_intent(scores)
    plot_segment_heatmap(scores)
    plot_score_distribution(scores)


def top_average_upsell_item(scores: list[ScoreResult]) -> tuple[str, float]:
    """Return the upsell item with the highest average synthetic intent score."""

    items = sorted({score.upsell_item for score in scores})
    averages = {
        item: mean(score.intent_score for score in scores if score.upsell_item == item)
        for item in items
    }
    top_item = max(averages, key=averages.get)
    return top_item, round(averages[top_item], 2)


def print_demo_examples(
    customers: list[CustomerProfile], recommendations: list[RecommendationResult]
) -> None:
    """Print a few synthetic customers and their top recommendations for demos."""

    recommendations_by_customer = {
        recommendation.customer_id: recommendation for recommendation in recommendations
    }
    print("\nDemo examples:")
    for customer in customers[:3]:
        recommendation = recommendations_by_customer[customer.customer_id]
        print(
            f"- {customer.customer_id}: {customer.segment}, {customer.visit_time}, "
            f"usually orders {customer.usual_order}"
        )
        print(
            f"  Top upsell: {recommendation.top_1_item} "
            f"({recommendation.top_1_score:.2f}) - {recommendation.reasoning}"
        )


# command line entry point

def run_synthetic_batch() -> None:
    """Run synthetic batch mode and create all customer, score, and chart outputs."""

    customers = generate_synthetic_customers()
    items = define_upsell_items()
    scores = score_customer_upsell_pairs(customers, items)
    recommendations = rank_upsells_for_customers(customers, scores)
    top_item, top_score = top_average_upsell_item(scores)

    export_outputs(customers, scores, recommendations)
    create_visualizations(scores)

    print("Synthetic batch complete")
    print(f"- Generated {len(customers)} synthetic customers")
    print(f"- Scored {len(items)} upsell items for each customer")
    print(f"- Created {len(scores)} customer-item intent scores")
    print(f"- Exported CSV/JSON files to {OUTPUT_DIR}/")
    print(f"- Saved figures to {FIGURES_DIR}/")
    print(f"- Top average upsell item: {top_item} ({top_score:.2f})")
    print(f"- Open {OUTPUT_DIR / 'top_recommendations.csv'} first")
    print_demo_examples(customers, recommendations)


def run_single_order_scoring(input_path: Path) -> None:
    """Load one live-order JSON file, score it, and export ranked recommendations."""

    with input_path.open("r", encoding="utf-8") as file:
        raw_order = json.load(file)

    order = normalize_order(raw_order)
    recommendations = score_order_context(order)
    export_recommendations(recommendations, "live_order_recommendations")

    print("Single order scoring complete")
    print(f"- Loaded order ID: {order.order_id}")
    print(f"- Cart items: {', '.join(order.cart_items)}")
    print(f"- Available upsells: {', '.join(order.available_upsells)}")
    print("- Top 3 recommendations:")
    for recommendation in recommendations[:3]:
        print(
            f"  {recommendation.rank}. {recommendation.recommended_item} "
            f"({recommendation.intent_score:.2f}) - {recommendation.reason}"
        )
    print(f"- Exported recommendations to {OUTPUT_DIR}/live_order_recommendations.*")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Serv SSR upsell prototype")
    parser.add_argument(
        "--mode",
        choices=("synthetic", "score"),
        default="synthetic",
        help="Run synthetic batch mode or score one order JSON file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=EXAMPLES_DIR / "sample_live_order.json",
        help="Input JSON path for --mode score.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested prototype mode."""

    args = parse_args()
    if args.mode == "synthetic":
        run_synthetic_batch()
    else:
        run_single_order_scoring(args.input)


if __name__ == "__main__":
    main()
