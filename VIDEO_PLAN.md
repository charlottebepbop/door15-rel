# Video plan: about 2 minutes

> **Post-recording audit note:** After recording the walkthrough video, an independent audit identified four methodological issues (customer/people leakage, shipping-limit approval leakage, unequal training cohorts, and midnight-timestamp late labels) plus a stronger earliest-promised-date baseline (0.882 ROC-AUC). The spoken claim at 1:34 ("completed orders are never late") was inaccurate: 182 of the 1,734 removed completed orders were late, and the leak was that their outcomes were already in the delivery log. All corrections are documented in `README.md` and scheduled for a full leak-free rerun on 1 January 2027.

Numbers come from `results/results.md`, `results/run_rel.log` and `results/leaky_first_attempt/run_rel.log`. Read them off the screen as shown. Record the screen with the terminal and README side by side.

## Shot list

| Time | On screen | Voiceover |
|---|---|---|
| 0:00 to 0:15 | The nine CSV names in `data/prepared/`, then `config/olist_database.yaml` | V1 |
| 0:15 to 0:35 | `config/late_delivery.yaml`, the label query highlighted | V2 |
| 0:35 to 0:55 | `src/run_rel.py`, the three calls: `from_yaml`-style spec, `fit`, `predict` | V3 |
| 0:55 to 1:15 | `src/flat_baselines.py` scrolling through the seller history function | V4 |
| 1:15 to 1:40 | `results/results.md` table, cursor on the earliest-promised-date and TabPFN-Rel rows, then the paired bootstrap table | V5 |
| 1:40 to 1:55 | `results/leaky_first_attempt/run_rel.log` next to the README leak section | V6 |
| 1:55 to 2:05 | README audit findings and limitations list | V7 |

## Voiceover

**V1.** Olist is a Brazilian shop with nine linked tables. Orders, items, payments, customers, sellers, products, categories, people, and a log of finished deliveries.

**V2.** The task: take every order placed in the last 14 days that has not arrived yet. Will it arrive after the promised date? The test date is 15 August 2018. Training stops earlier.

**V3.** TabPFN-Rel gets the tables and a YAML file with the keys and time columns. It follows the foreign keys, builds the features, and predicts. I wrote no manual feature joins for TabPFN-Rel.

**V4.** For comparison I built the flat table by hand. To estimate seller reliability for an order, the model follows orders to items to sellers to historical deliveries, using deliveries completed before the prediction date.

**V5.** On 2,203 outstanding test orders, 321 were late. TabPFN-Rel scores a ROC-AUC of 0.868. TabPFN on my hand-built table with seller history scores 0.866. LightGBM on the same table scores 0.866. Ranking by earliest promised delivery date beats all three on ROC-AUC at 0.882, with 0.666 AP. Without delivery history, the flat models fall to 0.835 for TabPFN and 0.823 for LightGBM.

**V6.** My first version scored 0.955. That was too good. 182 of the 1,734 removed completed orders were late, and the leak was that their outcomes were already visible in the delivery log. Restricting that first model to the 2,203 outstanding orders gives 0.872 ROC-AUC and 0.683 AP.

**V7.** This is one test date, one seed, and an alpha library. TabPFN-Rel matched a careful hand-built pipeline from a YAML file, while a simple earliest-deadline rule exposed the limits of both.

## Checks before recording

- Re-read each number against `results/results.md` after any rerun.
- Keep the token and the shell environment off screen.
- Say "TabPFN-Rel", not "the model", on first mention.
