# Use case: Recommend next-service preparation

**Target:** reduce avoidable leftovers without causing frequent stock-outs.

**Decision user:** campus canteen manager.

**Inputs:** next-service date, service day type, planned event flag, exam-day
flag, and weather. Historical services are read from the cleaned ledger. Unit
cost, selling price, salvage value, shortage penalty, shelf life, and safety cap
are configuration assumptions in `config.yaml`.

**Output:** per configured menu item, the app displays the point demand
forecast, an 80% interval based on validation residuals, a preparation quantity
rounded up and clipped to the configured safety cap, an expected cost under
validation residual scenarios, and the critical ratio. The manager may override
any quantity with a required reason. The override log includes model quantity,
forecast, manager quantity, reason, and UTC timestamp.

**Main flow:** manager chooses the service context; the saved model calculates
advice; the dashboard shows the changed-event comparison; the manager accepts
or enters a reasoned override and can download the CSV log.

**Alternate flows:** a manager corrects a closure flag in the data ledger and
re-trains; a mentor uploads a schema-checked CSV to see a next-service forecast
and retrospective error against observed sales (which can be a lower bound).
Invalid schema or reconciliation rows are reported without a traceback.

**Exclusions:** no automated food-safety judgment, real-time inventory
integration, customer-level tracking, or guarantee that synthetic results
represent a real canteen. The manager remains accountable for the final
decision.
