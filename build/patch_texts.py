"""Second-pass text patches so notebook markdown and report 1 match the final numbers."""
import nbformat, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def patch_nb(path, pairs):
    nb = nbformat.read(path, as_version=4); n = 0
    for c in nb.cells:
        if c.cell_type == 'markdown':
            for old, new in pairs:
                if old in c.source:
                    c.source = c.source.replace(old, new); n += 1
    nbformat.write(nb, path); print(path, 'patched cells:', n)


def patch_file(path, pairs):
    s = open(path, encoding='utf-8').read(); n = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new); n += 1
        else:
            print('  !! not found in', path, ':', old[:70])
    open(path, 'w', encoding='utf-8').write(s); print(path, 'replacements', n)


g_old = """**Reading the validation curves.** For gamma the training accuracy climbs monotonically towards
100 % while the CV accuracy peaks in the region gamma ~ 0.03-0.1 (gamma = 'scale' = 1/26 ~ 0.04)
and then falls back to the majority rate: the classic over-fitting signature - the model memorises
the training rows (each becomes its own bump) and generalises no better than guessing. Very small
gamma under-fits (both curves low and close together). For the forest, deeper trees drive the
training accuracy to ~98 % while CV accuracy saturates or slightly *decreases* beyond depth 5-10;
`min_samples_leaf` >= 5-10 and a small `max_features` reduce the train-CV gap without hurting (or
even improving) CV accuracy - more regularisation suits this noisy data set."""
g_new = """**Reading the validation curves.** For gamma the training accuracy climbs monotonically from
~33 % to ~97 % while the CV accuracy stays flat between 30 % and 32 % - the train-CV gap widens
by more than 60 points without any gain in generalisation, which is the over-fitting signature:
with large gamma every training row becomes its own bump in the decision surface (each is its own
support vector), memorised but useless on new rows. With this little signal there is no visible CV
peak to exploit, which is why the grid search finds a flat landscape; very small gamma under-fits
(both curves low and close together, the model is nearly linear). For the forest the picture is
clearer: deeper trees drive the training accuracy from 36 % to 86 % while CV accuracy slightly
*decreases* beyond depth 3-5; `min_samples_leaf` >= 5 and a small `max_features` (1-2 of 26)
shrink the train-CV gap and even improve CV accuracy - more regularisation suits this noisy data."""
e_old = """**Is the improvement statistically significant?** The binomial test rejects "no better than the
majority baseline" only marginally (depending on the model, p is around or a little below 0.05)
and the label-permutation test shows the observed accuracy sits at the upper edge of what shuffled
labels achieve: there *is* a small amount of real signal (segment D is genuinely recognisable), but
it is weak."""
e_new = """**Is the improvement statistically significant?** Against the majority baseline only the random
forest clears the 5 % level (binomial p ~ 0.03); the two class-weighted SVMs do not (p ~ 0.19 and
0.33) - they trade accuracy for balanced recall. The label-permutation test tells a different
story: with shuffled labels the OvO SVM reaches only ~25 % on average (below the 31.6 % majority
rate, because a class-weighted classifier spreads its predictions over all four classes) and never
more than ~28 %, so the observed 32.5 % is clearly outside the null (p ~ 0.01). There *is* real
structure in the labels (segment D is genuinely recognisable), but it is weak."""
patch_file('build/nb_cls.py', [(g_old, g_new), (e_old, e_new)])
patch_nb('50_classification_analysis.ipynb', [(g_old, g_new), (e_old, e_new)])

s = open('build/nb_rf.py', encoding='utf-8').read()
i_start = "The attributes with a clearly positive accuracy drop are the ones the forest actually relies on"
i_old = s[s.index(i_start):s.index('A caveat for the sales team')]
i_new = """The attributes with a clearly positive accuracy drop are the ones the forest actually relies on
(see the bar chart; the ranking printed above is the one to quote). On this data **Age** is the only
attribute whose drop (~3 points) is clearly larger than its standard error; **Ever_Married** and
**Work_Experience** give small but positive drops (~1-1.5 points and ~1 point), **Graduated**,
**Gender**, **Profession** and **Var_1** are within noise of zero, and **Spending_Score** and
**Family_Size** are even slightly negative (permuting them does not hurt, i.e. the forest's splits on
them fit noise rather than signal). All effects are small because the whole model is only a few
points above the majority baseline - the labels in this version of the data carry little signal.

Does this make business sense for an automobile company?
* **Age** is the dominant driver and it should be: age proxies life stage and purchasing power.
  Segment D is markedly younger (median 33 vs 40-47 for the others) - a first-car / entry-model
  audience - whereas B and C are older.
* **Ever_Married** and **Work_Experience** are also life-stage variables (household formation,
  career stage) and plausibly separate the family-car buyers from the single commuters.
* **Spending_Score** *should* matter for a sales segmentation (Low spenders are over-represented
  in A and D in the cross-tabulation), yet the forest does not gain from it: its information is
  largely redundant with Age/Ever_Married (married, older customers are the Average/High spenders),
  so permuting it alone changes little - a reminder that permutation importance of correlated
  attributes is shared/under-stated.
* **Gender** carries no information, which is reassuring from a fairness perspective, and the
  anonymised **Var_1** contributes nothing.

"""
patch_file('build/nb_rf.py', [(i_old, i_new)])
rf = open('rf_from_scratch.py', encoding='utf-8').read()
src = open('build/nb_rf.py', encoding='utf-8').read()
open('build/nb_rf_full.py', 'w', encoding='utf-8').write(src.replace('__RF_SOURCE__', rf))
patch_nb('50_random_forest.ipynb', [(i_old, i_new)])

r_pairs = [
("""<p>Permuting on held-out rather than training data matters: on the training rows a deep forest "needs" even noise features it has memorised. <b>Age</b> dominates, followed by a group
of <b>Profession, Spending_Score, Work_Experience and Family_Size</b>; <b>Gender, Graduated and Ever_Married</b> are at zero and <b>Var_1</b> is marginal. All drops are small (at most
~3 points) because the model itself is only a few points above the majority rate. The ranking makes business sense for a car maker: age and profession/work experience
describe life stage and purchasing power (segment D is markedly younger - median age 33 vs 40-47 - and over-represented among Healthcare and Marketing staff), spending score
measures willingness to spend (Low spenders concentrate in A and D), family size relates to the family-car vs. single-vehicle question, and the absence of a gender effect is
welcome from a fairness standpoint. Given the low accuracy these are tendencies that tilt the odds, not rules.</p>""",
 """<p>Permuting on held-out rather than training data matters: on the training rows a deep forest "needs" even noise features it has memorised; we permute each raw attribute in
the held-out fold of every CV split (10 permutations x 5 folds), so every row is held out once. <b>Age</b> is the only attribute with a drop clearly above its standard error
(~3 points); <b>Ever_Married</b> and <b>Work_Experience</b> contribute ~1 point each; Graduated, Gender, Profession and Var_1 are within noise of zero, and Spending_Score and
Family_Size are slightly negative (their splits fit noise). All effects are small because the model itself is only a few points above the majority rate. The ranking makes
business sense for a car maker: age, marital status and work experience describe life stage and purchasing power (segment D is markedly younger - median age 33 vs 40-47 -
and over-represented among Healthcare and Marketing staff), i.e. first-car buyers vs. family-car buyers. Spending score <i>should</i> matter (Low spenders concentrate in A
and D) but its information is largely redundant with age and marital status, so permuting it alone changes little - permutation importance under-states correlated
attributes. The absence of a gender effect is welcome from a fairness standpoint. Given the low accuracy these are tendencies that tilt the odds, not rules.</p>"""),
("""weights the recalls even out at the cost of 1-2 accuracy points. For OvA the "all scores negative" share is very high without weights and drops with them, confirming the mechanism.""",
 """weights the recalls even out at the cost of ~1 accuracy point. For OvA the share of rows for which all four scores are negative is 92 % without weights and 0.5 % with them, confirming the mechanism."""),
("""Without weights both decompositions have a higher accuracy but much lower macro-F1 and recall of B/C in the single digits; with balanced""",
 """Without weights both decompositions have a higher accuracy but lower macro-F1: recall of B and C falls to ~0.20 while recall of A and D rises to 0.4-0.5 (OvA predicts D for half of its rows); with balanced"""),
("""<p>For gamma the training accuracy climbs monotonically to ~100 % while CV accuracy peaks around gamma ~ 0.03-0.1 (gamma = 'scale' = 1/26) and then falls back to the majority
rate - the over-fitting signature; tiny gamma under-fits with both curves low and close. For the forest, deeper trees push the training accuracy to ~86 % while CV accuracy saturates
or slightly decreases beyond depth 5-10; min_samples_leaf &gt;= 5-10 and a small max_features shrink the train-CV gap without hurting CV accuracy - this noisy data rewards regularisation.</p>""",
 """<p>For gamma the training accuracy climbs monotonically from ~33 % to ~97 % while CV accuracy stays flat at 30-32 %: the train-CV gap widens by 60 points with no gain in
generalisation - the over-fitting signature (every training row becomes its own support vector). With so little signal there is no CV peak to exploit, which is why the grid is flat; tiny
gamma under-fits with both curves low and close. For the forest, deeper trees push the training accuracy from 36 % to 86 % while CV accuracy slightly decreases beyond depth 3-5;
min_samples_leaf &gt;= 5 and a small max_features (1-2 of 26) shrink the train-CV gap and even improve CV accuracy - this noisy data rewards regularisation.</p>"""),
("""mean {pc(sig['perm_mean'], 2)} and maximum {pc(sig['perm_max'], 2)}; the observed {pc(sig['ovo_acc'], 2)} has p = {sig['perm_p']:.3f}. So there is real but weak signal (mostly the recognisable young segment D).</p>""",
 """mean {pc(sig['perm_mean'], 2)} and maximum {pc(sig['perm_max'], 2)}; the observed {pc(sig['ovo_acc'], 2)} has p = {sig['perm_p']:.3f}. The permutation null lies <i>below</i> the majority rate because a
class-weighted classifier spreads its predictions over all four classes; so the class-weighted SVMs are clearly better than structure-less labels (permutation test) but not significantly
more accurate than the majority rule (binomial test), while the forest is marginally better than both. There is real but weak signal (mostly the recognisable young segment D).</p>"""),
]
patch_file('build/make_report1.py', r_pairs)
