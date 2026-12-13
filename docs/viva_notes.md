# Viva notes: Smart Canteen Food Waste Planner

## How it works

1. `config.yaml` lists the menu items, INR assumptions, safety caps, shelf
   lives, meal slot, and random seed.
2. `src/generate_data.py` creates clearly labelled SYNTHETIC service records
   and stores true demand separately for evaluation.
3. `src/validate.py` checks the stock equation and requires a reason for
   nonzero other disposal. Bad rows go into a rejected file.
4. `src/features.py` builds item, calendar, event, exam, weather, and past-sales
   features. It shifts sales so today's sales cannot predict today's demand.
5. `src/censoring.py` recognizes that a sell-out only tells us demand was at
   least the sales count. It estimates higher demand from comparable
   uncensored training services.
6. `src/train.py` uses earlier weeks to train, the next two weeks to choose a
   model, and the final two weeks only for testing.
7. `src/policies.py` combines a forecast and validation residuals to suggest a
   quantity. It rounds up and enforces the configured maximum.
8. `src/simulate.py` compares baseline, model point, and newsvendor policies on
   test data. Cost figures use explicit assumptions, not real canteen costs.
9. `app.py` shows dashboard advice, ledger corrections, charts, simulation,
   upload results, and overrides.
10. `src/reports.py` creates the SRS and final PDF from the saved evidence.

## Why these choices?

- **Synthetic dataset:** no authorized real canteen history was supplied.
  Synthetic data permits reproducible testing, but cannot prove real-world
  performance.
- **Rolling baseline:** it is simple and gives a fair comparison against more
  complex regressors.
- **Chronological split:** a future service must not affect a model trained for
  the past. Validation chooses the model; test is reserved for final scoring.
- **Random forest:** it had the lowest validation MAE in the run saved here.
  The choice is data-specific, not universal.
- **Censoring adjustment:** sold units are not true demand on a stock-out day.
  The estimate uses uncensored training examples only and has limits.
- **Newsvendor rule:** the critical ratio balances the cost of having too much
  food against the cost of running out.
- **Residual intervals:** errors on the validation days give a simple
  uncertainty range. It is empirical and not a statistical guarantee.
- **Safety cap:** the configured maximum is a hard limit on every suggested
  quantity.
- **No carry-over:** the simulation assumes any remaining service inventory
  does not carry into another service. The app does not decide food safety.
- **INR assumptions:** unit costs, prices, penalties, and salvage amounts are
  configurable examples. A manager must replace them with approved values.

## Fifteen likely questions and answers

1. **What does the app predict?**  
   Expected demand and a preparation quantity for every configured menu item
   at the next service.

2. **Why do you need a baseline?**  
   It shows whether machine learning improves on a simple average of the last
   four same-weekday services.

3. **What is data leakage?**  
   It is using information from after, or from the target service, to predict
   demand. The feature builder uses shifted prior sales only.

4. **Why are sales not always demand?**  
   When stock runs out, customers may want more than the canteen sold. Sales
   then give only a lower bound.

5. **How do you mark a censored day?**  
   It has zero leftovers and sales at least equal to prepared units after
   disposal.

6. **How is censored demand corrected?**  
   The code averages uncensored training sales for the same item that are no
   smaller than the observed sold count. If there are no peers, it uses sales.

7. **Why use a time split?**  
   Real recommendations predict the future, so validation and test dates must
   come after training dates.

8. **How was the final model chosen?**  
   By validation MAE. The test period did not select the model.

9. **What does the critical ratio mean?**  
   It is underage cost divided by total underage and overage costs. It chooses
   a demand-residual quantile for the preparation adjustment.

10. **Why can the recommendation exceed the forecast?**  
    The newsvendor quantity adds a selected positive residual quantile to
    protect against some under-forecasting.

11. **How reliable is the 80% interval?**  
    It is built from validation residuals. In this fixed synthetic test it
    covered 75.6% of evaluated rows, so it is not perfectly calibrated.

12. **What does an override record contain?**  
    Date, item, model quantity, forecast, manager quantity, reason, and UTC
    save time.

13. **How do you change the shortage penalty?**  
    Edit an item's `shortage_penalty` under `items` in `config.yaml`, then
    rerun generation/training. In the Scenario Simulator, change the slider
    for a temporary comparison.

14. **How do you change shelf life or add items live?**  
    Edit `shelf_life_hours` for a configured item. To add or rename an item,
    add an item entry with a unique `id`, label, cost, selling price, penalty,
    salvage value, shelf life, max safe quantity, and optional popularity.
    Save the YAML and rerun `python -m src.generate_data` and
    `python -m src.train`; restart or refresh the app. No source code change is
    needed for a normal item-set change.

15. **Can this app make food-safety decisions or prove real savings?**  
    No. It is a synthetic educational decision-support project. Managers must
    apply food-safety rules and validate any cost assumptions against real,
    authorized data.

## Before the review

- Replace `[STUDENT NAME]`, `[ID]`, and `[MENTOR]`.
- Collect authorized spot counts; do not overwrite raw synthetic records.
- Take current app screenshots and add them to the report.
- Add the published repository link and record the actual Cloud deployment.
- Prepare a 3-5 minute demonstration showing an event change, penalty
  scenario, data ledger, and override download.
