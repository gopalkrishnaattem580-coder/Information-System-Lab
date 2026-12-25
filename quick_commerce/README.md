# Quick-commerce: what drives satisfaction, and who may leave?

Reviews of Zepto, Blinkit, Instamart and JioMart, plus a published customer survey, analysed in R and Python.

| Question | Answer | Where |
| --- | --- | --- |
| Do ratings differ by topic? | Yes. Reviews about one topic only: ANOVA F = 278, eta squared = 0.27, n = 4,470 | `results/reviews2025_anova.csv` |
| What drives the star rating? | Delivery speed first (59% of random forest importance), then price (13%), product quality (11%) and discounts (8%) | `results/driver_ranking.csv` |
| How well does the model predict? | Random forest: cross-validated R2 = 0.66 on 4,793 reviews; R2 = 0.27 and correlation 0.63 on 3,230 reviews from the other dataset | `results/driver_models.csv` |
| Do unhappy customers fall into groups? | Six stable complaint groups in 3,333 one- and two-star reviews; the largest (33%) is about customer service and product quality | `results/complaint_groups.csv` |
| Does one complaint group leave more? | No clear sign. The share who say they are leaving does not differ reliably (p = 0.052 in 2025, p = 1.0 in 2024) | `results/complaint_groups.csv` |
| What does a published survey say? | Delivery reliability, product quality and price satisfaction drive satisfaction; discounts do not. **The survey fails basic consistency checks**, see below | `results/survey_checks.csv` |

![Drivers](results/drivers.png)

## Data (not stored here)

Put these files in `data/`:

| File | Source | Licence |
| --- | --- | --- |
| `play_reviews_2025.csv` | `all_combined.csv` from Kaggle `kabhishm/zepto-blinkit-instamart-google-playstore-reviews`: 30,000 reviews | CC0 |
| `play_reviews_2024.csv` | `reviews.csv` from Kaggle `mannacharya/blinkit-vs-zepto-vs-instamart-reviews`: 4,620 reviews | MIT |
| `survey_full.xlsx` | `Data.xlsx` from [Mendeley Data cw88nb7822](https://doi.org/10.17632/cw88nb7822.1) (Ashish Chandra): 1,263 records | CC BY 4.0 |

## Run

```
Rscript reviews_analysis.R      # needs dplyr, tidyr, readr, stringr, tidytext, ggplot2
pip install -r requirements.txt
python review_drivers.py        # about 2 minutes
python complaint_segments.py
python segments.py
```

## Limits

- People who write reviews are not typical customers, and themes come from keyword rules. Many reviews are in Hinglish, which the English word list misses.
- The results are associations, not proof of cause.
- Price outranks discounts because it comes up more often. For one praised or criticised mention, the two move the rating about equally (0.84 and 0.86 stars).
- The 2024 file is mostly one-star reviews, so the model ranks those reviews reasonably but does not predict their level well.
- The survey answers contradict each other: 492 of 887 users say they used a platform they also say they do not know, and items per order has no link with spend per order (Spearman 0.05). Treat the survey results as a worked example, not as evidence.

Code written with Claude (Anthropic) and reviewed against the outputs in `results/`.
