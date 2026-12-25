# reviews_analysis.R - what drives star ratings of quick-commerce apps?
#
# Data   30,000 Google Play reviews (Zepto, Blinkit, Instamart; Kaggle, CC0) and, as a check,
#        4,620 older reviews (Zepto, Blinkit, JioMart; Kaggle, MIT).
# Steps  1 keep reviews that say something (4+ words, duplicates removed)
#        2 sentiment: Bing word list, with "not good" counted as negative
#        3 theme: keyword rules for speed, service, price, discounts, quality, stock, app
#        4 ANOVA of ratings between apps and between themes, with effect sizes
#        5 regression of rating on all themes together
suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(stringr); library(tidytext); library(ggplot2)
})
dir.create("results", showWarnings = FALSE)

THEMES <- c(
  "Delivery speed"    = "\\b(fast|quick|quickly|speed|late|delay\\w*|slow|minutes?|mins?|on time|in time|waiting|hours?|before time)\\b",
  "Customer service"  = "\\b(customer (care|service|support|executive)|support|refund\\w*|complain\\w*|chat ?bot|helpline|resolve\\w*|resolution|replacement|replace)\\b",
  "Price and charges" = "\\b(price\\w*|pricing|expensive|costly|cheap\\w*|affordable|charges?|charged|fees?|mrp|overpriced|high rates?|rates)\\b",
  "Discounts"         = "\\b(discount\\w*|offers?|coupons?|cash ?back|free cash|promo\\w*|deals?)\\b",
  "Product quality"   = "\\b(quality|fresh|rotten|expired?|expiry|damaged?|spoil\\w*|stale|broken|defective)\\b",
  "Wrong or missing"  = "\\b(wrong|missing|incorrect|incomplete|not (received|delivered)(?! (on|in) time)|never (received|delivered)|didn'?t (receive|deliver)|cancel\\w*)\\b",
  "App and payment"   = "\\b(login|log in|otp|update|crash\\w*|bugs?|glitch\\w*|interface|ui|payment|upi|location|address)\\b")

prepare <- function(d) {
  d <- d |>
    mutate(text = str_squish(str_to_lower(str_replace_all(text, "[\u2018\u2019]", "'"))), words = str_count(text, "\\S+")) |>
    filter(words >= 4) |>
    distinct(app, text, .keep_all = TRUE) |>
    mutate(id = row_number())
  for (n in names(THEMES)) d[[n]] <- as.integer(str_detect(d$text, THEMES[[n]]))
  tok <- d |> select(id, text) |> unnest_tokens(word, text) |>
    group_by(id) |> mutate(flip = lag(word, default = "") %in% c("not", "no", "never", "don't", "isn't", "wasn't", "didn't") |
                             lag(word, 2, default = "") %in% c("not", "never", "don't")) |> ungroup() |>
    inner_join(get_sentiments("bing"), by = "word", relationship = "many-to-many") |>
    mutate(v = if_else(sentiment == "positive", 1, -1) * if_else(flip, -1, 1)) |>
    group_by(id) |> summarise(net = sum(v), hits = n(), .groups = "drop")
  d |> left_join(tok, by = "id") |>
    mutate(sentiment = if_else(is.na(hits), 0, net / hits), themes = rowSums(across(all_of(names(THEMES)))))
}

eta2 <- function(fit) { s <- summary(fit)[[1]][["Sum Sq"]]; s[1] / sum(s) }

anova_table <- function(d, what, by, label) {
  f <- as.formula(paste(what, "~", by)); d[[by]] <- factor(d[[by]])
  a <- aov(f, d); s <- summary(a)[[1]]
  tibble(test = label, n = nrow(d), groups = nlevels(d[[by]]), F = s[["F value"]][1], p = s[["Pr(>F)"]][1], eta2 = eta2(a),
         p_welch = oneway.test(f, d)$p.value, p_kruskal = kruskal.test(f, d)$p.value)
}

analyse <- function(d, tag) {
  out <- function(x, n) write_csv(x, file.path("results", paste0(tag, "_", n, ".csv")))
  one <- d |> filter(themes == 1) |> pivot_longer(all_of(names(THEMES)), names_to = "theme") |> filter(value == 1)

  app <- d |> group_by(app) |> summarise(reviews = n(), rating = mean(rating_num), one_star = mean(rating_num == 1),
                                         five_star = mean(rating_num == 5), sentiment = mean(sentiment))
  out(app, "by_app"); print(app)

  th <- bind_rows(lapply(names(THEMES), function(n) {
    x <- d[d[[n]] == 1, ]
    tibble(theme = n, reviews = nrow(x), share = nrow(x) / nrow(d), rating = mean(x$rating_num), one_star = mean(x$rating_num == 1),
           sentiment = mean(x$sentiment)) })) |> arrange(desc(share))
  out(th, "by_theme"); print(th)

  FAST <- "\\b(fast|quick|quickly|on time|in time|before time)\\b"
  LATE <- "\\b(late|delay\\w*|slow|waiting|not on time|never on time)\\b"
  sp <- bind_rows(
    d |> filter(str_detect(text, FAST), !str_detect(text, LATE), !str_detect(text, "\\b(not|never|don'?t|no)\\b")) |> summarise(wording = "fast or on time", n = n(), rating = mean(rating_num), one_star = mean(rating_num == 1)),
    d |> filter(str_detect(text, LATE), !str_detect(text, "\\b(fast|quick|quickly)\\b")) |> summarise(wording = "late or slow", n = n(), rating = mean(rating_num), one_star = mean(rating_num == 1)))
  out(sp, "speed_wording"); print(sp)

  s <- d |> filter(!is.na(hits), rating_num != 3, sentiment != 0)
  chk <- tibble(correlation = cor(d$sentiment, d$rating_num, method = "spearman"), scored = nrow(s), scored_share = nrow(s) / sum(d$rating_num != 3),
                accuracy = mean((s$sentiment > 0) == (s$rating_num > 3)))
  out(chk, "sentiment_check"); print(chk)

  an <- bind_rows(anova_table(d, "rating_num", "app", "Rating by app"), anova_table(d, "sentiment", "app", "Sentiment by app"),
                  anova_table(one, "rating_num", "theme", "Rating by theme (one-theme reviews)"),
                  anova_table(one, "sentiment", "theme", "Sentiment by theme (one-theme reviews)"))
  out(an, "anova"); print(an)
  tk <- TukeyHSD(aov(rating_num ~ theme, one |> mutate(theme = factor(theme))))$theme |> as.data.frame() |> tibble::rownames_to_column("pair")
  out(tk, "tukey_theme")
  out(one |> group_by(theme) |> summarise(n = n(), rating = mean(rating_num), sentiment = mean(sentiment)) |> arrange(rating), "one_theme")

  m <- d; names(m) <- make.names(names(m)); v <- make.names(names(THEMES))
  full <- lm(as.formula(paste("rating_num ~ app + log(words) +", paste(v, collapse = "+"))), m)
  ci <- confint(full)
  co <- tibble(theme = names(THEMES), stars = coef(full)[v], low = ci[v, 1], high = ci[v, 2], p = summary(full)$coefficients[v, 4],
               r2_lost = sapply(v, function(x) summary(full)$r.squared - summary(update(full, paste(". ~ . -", x)))$r.squared)) |> arrange(stars)
  out(co, "regression"); print(co); cat("R2", summary(full)$r.squared, " n", nobs(full), "\n")
  invisible(list(d = d, one = one, reg = co, th = th))
}

new <- read_csv("data/play_reviews_2025.csv", show_col_types = FALSE) |> transmute(app, text = content, rating_num = score)
old <- read_csv("data/play_reviews_2024.csv", show_col_types = FALSE) |>
  transmute(app = recode(platform, zepto = "Zepto", blinkit = "Blinkit", jiomart = "JioMart"), text = review, rating_num = rating)
cat("All 2025 reviews:", nrow(new), " mean rating by app\n"); print(new |> group_by(app) |> summarise(mean(rating_num)))
cat("\n=== 2025 reviews ===\n"); a <- analyse(prepare(new), "reviews2025")
cat("\n=== 2024 reviews (check) ===\n"); b <- analyse(prepare(old), "reviews2024")

# hand the cleaned reviews and the word list to the Python step
write_csv(a$d |> select(app, rating = rating_num, words, text, all_of(names(THEMES))), "data/prepared_2025.csv")
write_csv(b$d |> select(app, rating = rating_num, words, text, all_of(names(THEMES))), "data/prepared_2024.csv")
write_csv(tibble(theme = names(THEMES), pattern = unname(THEMES)), "data/themes.csv")
write_csv(get_sentiments("bing"), "data/bing.csv")

# figure: stars gained or lost when a theme is mentioned, both years
f <- bind_rows(a$reg |> mutate(year = "2025 reviews (11,329)"), b$reg |> mutate(year = "2024 reviews (4,619)")) |>
  mutate(theme = factor(theme, levels = a$reg$theme))
p <- ggplot(f, aes(stars, theme, colour = year)) + geom_vline(xintercept = 0, colour = "grey60") +
  geom_errorbarh(aes(xmin = low, xmax = high), height = 0, linewidth = 0.8, position = position_dodge(0.5)) +
  geom_point(size = 2.8, position = position_dodge(0.5)) + scale_colour_manual(values = c("#f47230", "#257de0")) +
  labs(title = "Speed lifts the star rating; service problems sink it", x = "Change in star rating when the theme is mentioned (95% interval)",
       y = NULL, colour = NULL) + theme_minimal(base_size = 12) +
  theme(legend.position = "top", panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(), plot.title = element_text(face = "bold"))
ggsave("results/themes.png", p, width = 8.5, height = 4.4, dpi = 160, bg = "white")

set.seed(1)
a$d |> filter(themes >= 1) |> slice_sample(n = 60) |> select(app, rating_num, text, all_of(names(THEMES))) |> write_csv("data/theme_sample.csv")   # read these by eye
