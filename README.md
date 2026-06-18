# Serv SSR Upsell Prototype

Small Python prototype for cold-start drive-thru upsell recommendations. It generates synthetic order contexts, scores five upsell items, and exports ranked recommendations with simple explanations.

Synthetic data is used only to bootstrap the workflow. Real order data and accepted or declined upsell outcomes would be needed before using this in production.

## quick start

```bash
pip install -r requirements.txt
python serv_ssr_upsell.py --mode synthetic
python serv_ssr_upsell.py --mode score --input examples/sample_live_order.json
```

## files to review

- `serv_ssr_upsell.py`: main pipeline and scoring logic
- `examples/sample_live_order.json`: sample live-order input
- `outputs/top_recommendations.csv`: top recommendations for synthetic customers
- `outputs/live_order_recommendations.json`: ranked output for one order
- `outputs/figures/average_intent_by_item.png`: quick score summary

## modes

Synthetic batch:

```bash
python serv_ssr_upsell.py --mode synthetic
```

Single order:

```bash
python serv_ssr_upsell.py --mode score --input examples/sample_live_order.json
```

## scoring

The scorer uses local, explainable signals:

- time of day fit
- cart pairing
- customer segment
- price sensitivity
- dietary fit
- basket expansion potential

The signals are combined into an intent score from `0.0` to `1.0`. No external APIs are used.

## input contract

`OrderContext` fields:

- `order_id`
- `store_id`
- `timestamp`
- `visit_time`
- `order_channel`
- `cart_items`
- `available_upsells`
- `customer_segment`
- `party_size`
- `returning_customer`

## output contract

`UpsellRecommendation` fields:

- `order_id`
- `recommended_item`
- `intent_score`
- `rank`
- `reason`
- `scoring_signals`

## outputs

Synthetic mode writes:

- `outputs/synthetic_customers.csv`
- `outputs/upsell_scores.csv`
- `outputs/top_recommendations.csv`
- `outputs/results.json`
- `outputs/figures/average_intent_by_item.png`
- `outputs/figures/segment_item_heatmap.png`
- `outputs/figures/intent_score_distribution.png`

Single-order mode writes:

- `outputs/live_order_recommendations.csv`
- `outputs/live_order_recommendations.json`

## production path

1. Use synthetic scoring to bootstrap the cold-start workflow.
2. Log real upsell offers with accepted or declined outcomes.
3. Calibrate scores against conversion, attach rate, and order value lift.
4. Blend or replace the heuristic scorer with a learned ranking model.
5. Continue validating recommendations through A/B tests.

## limitations

Synthetic intent is not ground truth. The current scorer does not include real pricing, inventory, promotions, margins, or long-term customer history.
