# Quick-commerce: what drives satisfaction, and who may leave?

Reviews of Zepto, Blinkit, Instamart and JioMart, plus a small customer survey, analysed in R and Python.

| Question | Answer | Where |
| --- | --- | --- |
| Do ratings differ by topic? | Yes. Reviews about one topic only: ANOVA F = 278, eta squared = 0.27, n = 4,470 | `results/reviews2025_anova.csv` |
| What drives the star rating? | Delivery speed first (59% of random forest importance), then price (13%), product quality (11%) and discounts (8%) | `results/driver_ranking.csv` |
| How well does the model predict? | Random forest: cross-validated R2 = 0.66 on 4,793 reviews; R2 = 0.27 and correlation 0.63 on 3,230 reviews from the other dataset | `results/driver_models.csv` |
| Are there customer segments? | Two: 53 satisfied and 46 lukewarm users. Only 99 users, so provisional | `results/segment_profile.csv` |

![Drivers](results/drivers.png)

## Data (not stored here)

Put these files in `data/`:

| File | Source | Licence |
| --- | --- | --- |
| `play_reviews_2025.csv` | `all_combined.csv` from Kaggle `kabhishm/zepto-blinkit-instamart-google-playstore-reviews`: 30,000 reviews | CC0 |
| `play_reviews_2024.csv` | `reviews.csv` from Kaggle `mannacharya/blinkit-vs-zepto-vs-instamart-reviews`: 4,620 reviews | MIT |
| `survey.xlsx` | 150-record sample published in GitHub `medisettivinay0519/quick-commerce-marketing-research`. It appears to come from [Mendeley Data cw88nb7822](https://doi.org/10.17632/cw88nb7822.1) (Ashish Chandra, CC BY 4.0), which has 1,263 records | see source |

## Run

```
Rscript reviews_analysis.R      # needs dplyr, tidyr, readr, stringr, tidytext, ggplot2
pip install -r requirements.txt
python review_drivers.py        # about 2 minutes
python segments.py
```

## Limits

- People who write reviews are not typical customers, and themes come from keyword rules. Many reviews are in Hinglish, which the English word list misses.
- The results are associations, not proof of cause.
- Price outranks discounts because it comes up more often. For one praised or criticised mention, the two move the rating about equally (0.84 and 0.86 stars).
- The 2024 file is mostly one-star reviews, so the model ranks those reviews reasonably but does not predict their level well.
- The share of users not likely to continue (50% against 32%) is not a statistically significant gap (p = 0.10) with 99 users.

Code written with Claude (Anthropic) and reviewed against the outputs in `results/`.
