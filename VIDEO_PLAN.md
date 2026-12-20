# Video plan: about 2 minutes

Numbers come from `results/results.md`, `results/run_rel.log` and `results/leaky_first_attempt/run_rel.log`. Read them off the screen as shown. Record the screen with the terminal and README side by side.

## Shot list

| Time | On screen | Voiceover |
|---|---|---|
| 0:00 to 0:15 | The nine CSV names in `data/prepared/`, then `config/olist_database.yaml` | V1 |
| 0:15 to 0:35 | `config/late_delivery.yaml`, the label query highlighted | V2 |
| 0:35 to 0:55 | `src/run_rel.py`, the three calls: `from_yaml`-style spec, `fit`, `predict` | V3 |
| 0:55 to 1:15 | `src/flat_baselines.py` scrolling through the seller history function | V4 |
| 1:15 to 1:40 | `results/results.md` table, cursor on the TabPFN-Rel row, then the paired bootstrap table | V5 |
| 1:40 to 1:55 | `results/leaky_first_attempt/run_rel.log` next to the README leak section | V6 |
| 1:55 to 2:05 | README limitations list | V7 |

## Voiceover

**V1.** Olist is a Brazilian shop with nine linked tables. Orders, items, payments, customers, sellers, products, categories, people, and a log of finished deliveries.

**V2.** The task: take every order placed in the last 14 days that has not arrived yet. Will it arrive after the promised date? The test date is 15 August 2018. Training stops earlier.

**V3.** TabPFN-Rel gets the tables and a YAML file with the keys and time columns. It follows the foreign keys, builds the features, and predicts. I wrote no join.

**V4.** For comparison I built the flat table by hand. The seller history was the hard part. Every training date needs its own cut of the delivery log, so the future never leaks in.

**V5.** On 2,203 test orders, 321 were late. TabPFN-Rel scores a ROC-AUC of 0.868. TabPFN on my hand-built table with seller history scores 0.866. LightGBM on the same table scores 0.866. The paired difference is within noise. Without the seller history, the hand-built tables fall to 0.835 for TabPFN and 0.823 for LightGBM.

**V6.** My first version scored 0.955. That was too good. Orders already delivered are never late, and the delivery log showed them. I kept only orders still in transit and the score dropped to what you see here.

**V7.** This is one test date, one seed, and an alpha library. TabPFN-Rel matched a careful hand-built pipeline from a YAML file. It did not beat it.

## Checks before recording

- Re-read each number against `results/results.md` after any rerun.
- Keep the token and the shell environment off screen.
- Say "TabPFN-Rel", not "the model", on first mention.
