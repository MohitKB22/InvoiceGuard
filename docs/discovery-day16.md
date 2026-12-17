# Discovery session (Day 16): success metrics with the AP manager

Fill this in during the session, then copy the agreed numbers into the `llm` profile of
`evals/thresholds.yaml`. The offline profile's floors are engineering regression guards, not
customer targets.

## Their world today

| Question | Answer |
|---|---|
| Invoices per month, and peak day |  |
| Share arriving by email vs portal upload |  |
| Clerk minutes per invoice today |  |
| Known leakage: overpayments or duplicates found last year (count, INR) |  |
| Payment-run cadence (what latency actually matters) |  |
| Who approves exceptions, and in which tool (Slack, email, ERP) |  |
| Value limit above which a person must always look |  |

## Targets

| Metric | Measured offline today | Target agreed | Why this number |
|---|---|---|---|
| Field-level extraction accuracy | 0.949 (template parser; letters unreadable) |  |  |
| Over-rate precision / recall | 1.000 / 1.000 |  |  |
| Quantity-mismatch precision / recall | 1.000 / 1.000 |  |  |
| Wrong-terms precision / recall | 1.000 / 1.000 |  |  |
| Duplicate precision / recall | 1.000 / 1.000 |  |  |
| Flags citing the governing clause | 1.000 |  |  |
| False clears (non-compliant invoice cleared) | 0 | 0 (non-negotiable) |  |
| Auto-cleared share | 0.41 (0.47 possible on this set) |  |  |
| p95 latency per invoice | ~30 ms offline |  |  |
| Model cost per invoice | USD 0 offline |  |  |

## Questions to settle

* Is a false review (clean invoice sent to a person) acceptable at any rate, or is there a
  staffing ceiling that turns it into a hard constraint?
* Tolerance on rates: exact, or a rounding band? Per vendor?
* Should a quantity overrun within a change-order tolerance pass?
* Are fuzzy duplicates (same vendor, date and total, new number) blocked or only flagged?
* Which exceptions may go straight to the vendor as a dispute, and which need internal sign-off?
