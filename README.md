# Serv SSR Upsell Prototype

This is a small Python prototype for Serv Technologies' drive-thru upsell assignment. It simulates a cold-start upsell recommender, scores five possible add-ons, and exports ranked recommendations with reasons.

The synthetic data is only here to bootstrap the workflow. In a real Serv setup, live order data and accepted or declined upsells would be used to calibrate the scores.

## quick start

```bash
pip install -r requirements.txt
python serv_ssr_upsell.py --mode synthetic
python serv_ssr_upsell.py --mode score --input examples/sample_live_order.json
```

Start reading in `serv_ssr_upsell.py` at `main()`. From there, look at `run_synthetic_batch()`, `run_single_order_scoring()`, and `score_order_context()`.

## what to look at first

- `outputs/top_recommendations.csv`: the easiest file to review first
- `outputs/upsell_scores.csv`: every customer and item score
- `outputs/live_order_recommendations.json`: sample live-order output with scoring signals
- `outputs/figures/average_intent_by_item.png`: quick visual summary

## what the project does

- creates 25 synthetic drive-thru customer profiles
- scores iced coffee, hash browns, cookie, protein wrap, and breakfast sandwich
- ranks the top three upsells for each synthetic customer
- supports a single-order scoring mode using `examples/sample_live_order.json`
- exports CSV, JSON, and charts under `outputs/`

## how the scoring works

The scoring is SSR-inspired, but local and simple. For each upsell, the code looks at signals like:

- time of day fit
- cart pairing
- customer segment
- price sensitivity
- dietary fit
- basket expansion potential

Those signals are combined into an intent score from `0.0` to `1.0`. In production, this could be replaced or blended with embeddings or a learned ranking model once real conversion data exists.

## input and output contract

`OrderContext` is the input shape a live order could map into:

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

`UpsellRecommendation` is the output shape:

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

## how this could connect to Serv

This prototype does not require private Serv data. Serv could pass a live drive-thru or POS order into the `OrderContext` schema, show the returned upsell recommendation, and log whether the customer accepted or declined it.

Once enough real outcomes exist, the scores could be calibrated against upsell conversion, average order value lift, attach rate, and A/B test results.

## production path

1. Start with synthetic SSR scoring for the cold-start phase.
2. Log real accepted and declined upsell offers.
3. Calibrate the intent scores against real outcomes.
4. Blend or replace the heuristic scorer with a learned ranking model.
5. Keep testing recommendations through A/B experiments.

## how I would explain it in an interview

"I built this as a cold-start prototype, not a final ML model. The synthetic batch lets me test the recommendation flow before real transaction data exists. The single-order mode shows how Serv could send in live order context and get back ranked upsells with explanation signals. The next step would be logging real accepted and declined offers, then using that data to calibrate or replace the heuristic scorer."

## limitations

Synthetic intent is not ground truth. The current scorer is a local approximation and does not include real prices, inventory, promotions, item margins, or long-term customer history. It should be validated with real upsell acceptance data before production use.
