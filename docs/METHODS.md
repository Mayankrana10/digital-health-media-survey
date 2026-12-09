# Methods

## 1. Study

Cross-sectional online survey (Google Forms), 2025, convenience sample of
152 adults. 26 questions in five sections: demographics, media consumption,
exposure to digital healthcare content, perceptions of that content, and
behavioural intentions. Perception and intention items use five-point
agreement scales (1 = strongly disagree, 5 = strongly agree). The full
item list is in `src/dhsurvey/codebook.py`.

## 2. Variables used in the inferential analysis

| Role | Variable | Item |
| --- | --- | --- |
| Outcome | `high_intent` = 1 if Q24 >= 4 | "I am more likely to use digital healthcare services in the future because of the content I have seen in entertainment media." |
| Predictor | `trust` | Q20, trust in the sources |
| Predictor | `informative` | Q17, content is informative |
| Predictor | `health_engagement` | Q9, engagement with health-related entertainment content |
| Scale | `perception_score` | Mean of Q16-Q21 |

## 3. Analyses

| # | Question | Method | Thesis section |
| --- | --- | --- | --- |
| 1 | How did people answer? | Counts, percentages, median, share agreeing (4-5) | 4.1-4.5 |
| 2 | Do the six perception items form one scale? | Cronbach's alpha | added |
| 3 | What predicts high intent? | Binary logistic regression (maximum likelihood, IRLS), odds ratios with 95% Wald CIs, likelihood-ratio test, McFadden R2 | 4.6.1 |
| 3b | Does that hold when adjusting for demographics? | Same model + gender, education, age 35+ | added |
| 4 | Does trust differ by age or education? | One-way ANOVA with eta squared; Kruskal-Wallis as a check that does not assume interval data; groups with n < 5 left out | 4.6.2 |
| 5 | Which perceptions move together? | Pearson (as in the thesis) and Spearman (suited to ordinal items); Holm-adjusted p-values | 4.6.3 |
| 6 | Is high intent linked to group membership? | Chi-square tests of independence, Cramer's V, expected-count check, Holm correction | named in the abstract |

Missing answers are handled by listwise deletion within each analysis.

## 4. Synthetic data

The original responses are not shared. `synth.py` creates a dataset that:

- reproduces every published frequency exactly (tests enforce this);
- links items through a Gaussian copula: 152 rows of correlated normal
  scores are drawn, then within each column the lowest-ranked rows receive
  the lowest answer, so frequencies are exact while rank correlations
  follow the target matrix;
- is deterministic for a given seed.

Because only frequencies and a few correlations were published, the joint
pattern of answers is an assumption. Coefficients estimated on the
synthetic data will therefore differ from the thesis values; the
"comparison with the thesis" table in the report shows by how much.
Gaps in the published numbers and how they were filled are listed in
`codebook.ASSUMPTIONS`.

## 5. Points to tighten before publication

These came up while rebuilding the analysis and are worth fixing in a
paper based on the thesis:

1. **Outcome definition.** Section 4.6.1 defines high intent as Q24 >= 4;
   the appendix describes intent as a "Yes"/"No" answer. The paper should
   state one definition.
2. **Which engagement item.** Q9 (engagement with health content) and Q19
   (content makes media more engaging) both measure engagement; name the one
   used.
3. **Chi-square.** The abstract names chi-square tests but the results report
   regression, ANOVA and correlation. Either report the chi-square results or
   drop the mention.
4. **Ordinal data.** Five-point items are ordinal. Report Spearman alongside
   Pearson, and consider an ordinal logistic model of Q24 as a sensitivity
   analysis.
5. **Multiple testing.** Several tests are run on one sample; report adjusted
   p-values.
6. **Effect sizes and uncertainty.** Report odds ratios with confidence
   intervals, not only coefficients and p-values.
7. **Sample.** A convenience sample that is young (45% aged 25-34), highly
   educated (47% master's or higher) and urban limits generalisation; say so
   and describe recruitment channels.
8. **Scale reliability.** Report Cronbach's alpha for any multi-item
   construct.
