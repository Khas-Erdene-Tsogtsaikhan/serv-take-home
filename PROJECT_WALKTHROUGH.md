# Project Walkthrough

## purpose

This project is a compact prototype for cold-start drive-thru upsell recommendations. It shows how order context can be converted into ranked upsell suggestions without using private data or external APIs.

## pipeline

1. Create synthetic customer profiles or load one live-style order.
2. Normalize the order into an `OrderContext`.
3. Score each available upsell with local signals.
4. Rank the upsells by intent score.
5. Export CSV, JSON, and charts for review.

## code map

- `main()` chooses the run mode.
- `run_synthetic_batch()` creates the synthetic batch outputs.
- `run_single_order_scoring()` scores `examples/sample_live_order.json`.
- `define_upsell_items()` stores the upsell metadata.
- `score_order_context()` ranks available upsells for one order.
- `calculate_scoring_signals()` contains the main scoring logic.
- `export_outputs()` and `export_recommendations()` write files to `outputs/`.
- `create_visualizations()` saves the charts.

## output map

- `synthetic_customers.csv`: generated customer profiles
- `upsell_scores.csv`: all customer and item scores
- `top_recommendations.csv`: top three upsells per synthetic customer
- `results.json`: full synthetic batch output
- `live_order_recommendations.json`: ranked output for the sample order
- `average_intent_by_item.png`: average item score
- `segment_item_heatmap.png`: segment by item score matrix
- `intent_score_distribution.png`: score distribution

## production notes

The synthetic profiles are only a starting point. A production version would use real order context, log each shown upsell, and track whether it was accepted or declined. Those outcomes could then calibrate the heuristic scores or train a ranking model.

## limitations

The current scores are explainable estimates, not measured customer intent. Real validation would need pricing, store context, promotion history, menu availability, and A/B test results.
