# AI Treasury Workflow

Three Python notebooks that automate common accounts-receivable and payments tasks: forecasting when customers will pay, matching incoming wires to open invoices, and flagging suspicious outgoing payments. Each notebook checks its results against a simple baseline so the improvement can be measured.

| Notebook | Task | Method | Result |
|---|---|---|---|
| `01_collection_date_model.ipynb` | Predict when each invoice will be paid | XGBoost | Average error of 2.58 days, 39% better than assuming payment on the due date |
| `02_remittance_matcher.ipynb` | Match wire payments to open invoices | LLM extraction plus Python validation rules | 82% matched automatically with no wrong matches, compared with 50% for pattern search |
| `03_payment_anomaly_flags.ipynb` | Flag duplicate, redirected or unusual payments | Control rules plus Isolation Forest | 98% of planted anomalies caught at 86% precision |

---

## 01. Collection date model

**Question:** when will each open invoice actually be paid?

**Data:** a public B2B invoice dataset from Kaggle (50,000 rows). After keeping paid invoices and removing duplicates, 39,158 invoices from 1,056 customers remain.

**Approach**
- Target: days paid late (negative means early)
- Features: customer payment terms, invoice amount, due-date timing, and each customer's past lateness. The customer history uses only invoices paid *before* the current invoice was posted, so the model never sees future information.
- Time-based split: the oldest 80% to train (31,326 invoices) and the newest 20% to test (7,832)

**Results on the test set (mean absolute error)**

| Method | Error |
|---|---|
| Assume paid on the due date | 4.26 days |
| Use the customer's past average | 3.37 days |
| XGBoost model | **2.58 days** |

Payment terms and customer history were the most important features.

---

## 02. Remittance matcher

**Question:** a customer sends a wire with a short, messy memo. Which open invoice(s) is it paying?

**Data:** 9,681 real open invoices from the same Kaggle dataset, plus 300 test wire payments generated against them. The memos include the cases that cause trouble in practice: clean references, several invoices in one payment, typos, partial invoice numbers, bank fees deducted, short payments, no reference at all, and PO numbers that look like invoice numbers.

**Approach**
1. **Extract:** an LLM (Gemini) reads each memo and returns the invoice numbers written in it. It is told not to guess or correct numbers.
2. **Validate:** Python rules check each reference before anything is approved:
   - the invoice exists and belongs to the paying customer
   - a typo (one digit off) or partial number resolves to exactly one of that customer's invoices
   - the amount paid matches the invoice total, allowing up to $35 for a bank wire fee
3. **Decide:** a payment is matched automatically only if every check passes. Everything else goes to a review queue with a stated reason.

The LLM never approves a match on its own. The rules check its output.

**Results**

| | Pattern search only | LLM plus rules |
|---|---|---|
| Auto-matched | 149 (50%) | **245 (82%)** |
| Auto-matches that were correct | 149 | **245 of 245** |
| Wrongly auto-matched | 0 | **0** |

All 55 payments that should have gone to review did, with reasons ("no invoice reference" or "amount differs").

---

## 03. Payment anomaly flags

**Question:** which outgoing vendor payments should a person check before they go out?

**Data:** a synthetic ledger of 10,180 payments to 250 vendors over one year. 180 anomalies were planted across six types: exact duplicates, near-duplicates with an edited invoice number, one-off bank account changes, large amount spikes, subtle off-hours payments, and round-number weekend payments. Eight vendors also change banks legitimately, to test false alarms.

**Approach**
- **Control rules:** same vendor and amount within 14 days (duplicate); first payment to a new account for an existing vendor (bank change); more than 5x the vendor's median payment.
- **Isolation Forest:** an unsupervised model that scores how unusual each payment is for its vendor (amount relative to history, weekend, off-hours, round amount). It never sees the anomaly labels.
- **Combined:** flag a payment if any rule fires or it is in the model's top 1% most unusual.

**Results**

| Method | Caught (of 180) | False alarms | Precision | Recall |
|---|---|---|---|---|
| Rules only | 124 | 8 | 94% | 69% |
| Isolation Forest (top 1%) | 81 | 21 | 79% | 45% |
| **Rules plus Isolation Forest** | **176** | **29** | **86%** | **98%** |

The two methods catch different problems. The rules catch every duplicate and bank change but miss the subtle off-hours and round-number payments. The model catches those and misses the duplicates.

---

## How to run

The notebooks were built in Google Colab.

1. Open a notebook in Colab.
2. Notebooks 01 and 02 download the Kaggle dataset `rajattomar132/payment-date-dataset` automatically with `kagglehub`.
3. Notebook 02 needs a Gemini API key saved in Colab Secrets as `GEMINI_API_KEY`.
4. Notebook 03 generates its own data and needs nothing extra.

Libraries: pandas, NumPy, scikit-learn, XGBoost, google-genai, kagglehub.

## Notes and limits

- The invoice data is public. The wire memos (02) and the payment ledger (03) are synthetic, so results on real company data would differ.
- The test cases in 02 and 03 were designed to cover known problem types. Real exceptions are messier.
- These are prototypes for review queues, not systems that release payments on their own.
