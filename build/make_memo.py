"""Builds 50_case_study_memo.pdf (<= 2 pages, non-technical) from build/case_results.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_common import html_doc, to_pdf, pdf_pages, ROOT

os.chdir(ROOT)
R = json.load(open("build/case_results.json"))
P = R["pilot"]; S = R["segments"]; T = R["target_profile"]; pol = {p["policy"][:2]: p for p in R["policies"]}
rec = pol["4."]; everyone = pol["1."]; seg = pol["3."]
ci = R["ci_recommended"]; best = R["best_model"]; thr = R["threshold"]
m = {x["model"]: x for x in R["models"]}[best]
segtab = {s["persona"]: s for s in S["table"]}
aff, fam, bud = segtab["Affluent big spenders"], segtab["Established deal-seeking families"], segtab["Budget-constrained low spenders"]
share_resp = rec["responders"] / P["k"]


def mu(x):
    return f"{x:,.0f} MU"


body = f"""
<h1 style="font-size:17pt">Memo - Should we run the second campaign, and whom should we contact?</h1>
<p class="meta"><b>To:</b> Chief Marketing Officer &nbsp;|&nbsp; <b>From:</b> Ekansh Patidar, Customer Analytics &nbsp;|&nbsp; <b>Subject:</b> Turning the loss-making pilot into a profitable targeted campaign</p>

<h3>1. Recommendation and expected profit</h3>
<p><b>Run the second campaign, but contact only the {rec['contacts']} customers (about {100*T['share']:.0f} % of the base) that our response model flags as likely buyers.</b>
The pilot contacted all {P['n']:,} customers: {P['k']} bought ({100*P['rate']:.1f} %, plausible range {100*P['ci'][0]:.1f}-{100*P['ci'][1]:.1f} %), which cost {mu(P['cost'])}, earned {mu(P['revenue'])} and
<b>lost {mu(-P['profit'])}</b>. The arithmetic is simple: a contact costs 3 MU and a sale brings 11 MU, so a customer is worth contacting only if their chance of buying is above
3/11 = 27 %. On average it is 15 % - that is why "everyone" lost money - but it is far above 27 % for an identifiable minority.</p>
<table style="font-size:9.5pt">
<tr><th>Policy</th><th>Customers contacted</th><th>Expected buyers</th><th>Expected profit</th></tr>
<tr><td>Contact everyone (repeat the pilot)</td><td>{everyone['contacts']:,}</td><td>{everyone['responders']}</td><td>{mu(everyone['expected_profit'])}</td></tr>
<tr><td>Contact no one</td><td>0</td><td>0</td><td>0 MU</td></tr>
<tr><td>Contact only the most responsive segment (affluent big spenders)</td><td>{seg['contacts']:,}</td><td>{seg['responders']}</td><td>{mu(seg['expected_profit'])}</td></tr>
<tr><td><b>Recommended: contact the customers scored above {100*thr:.0f} % by the response model</b></td><td><b>{rec['contacts']}</b></td><td><b>{rec['responders']}</b></td><td><b>{mu(rec['expected_profit'])}</b></td></tr>
</table>
<p>The recommended policy turns a {mu(-P['profit'])} loss into an expected <b>profit of about {mu(rec['expected_profit'])}</b>; allowing for sampling uncertainty we are 95 % confident it lies between
<b>{mu(ci[0])} and {mu(ci[1])}</b>. It reaches {100*share_resp:.0f} % of all the buyers we would get by contacting everyone, with {100*(1-rec['contacts']/P['n']):.0f} % fewer contacts, and more than half of the
people we contact are expected to buy ({100*rec['response_rate']:.0f} % vs {100*P['rate']:.0f} % in the pilot). The model is a transparent scoring rule (a logistic regression) built on the pilot
results; in testing it ranked customers well (area under the ROC curve {m['roc_auc']:.2f}, where 0.5 is guessing).</p>

<h3>2. Whom to target - three personas</h3>
<p>Our customer base falls into three segments; the model picks the most promising individuals <i>within</i> each of them, so the target list is not simply "the rich customers".</p>
<ul>
<li><b>The loyal connoisseur</b> (from the <i>affluent big spenders</i>, {aff['size']} customers, {100*aff['response_rate']:.0f} % responded in the pilot): high income, buys wine and meat by catalogue and in store,
usually no children at home, often living alone or divorced/widowed, bought recently and has accepted one of our earlier offers. About a quarter of this segment is on the target list -
they are its core.</li>
<li><b>The engaged family shopper</b> (from the <i>deal-seeking families</i>, {fam['size']} customers, {100*fam['response_rate']:.0f} % responded): mid income, long-standing customer, shops online and uses
promotions; the ones we target have responded to earlier campaigns and purchased in the last few weeks. Again roughly a quarter of the segment qualifies.</li>
<li><b>The budget-constrained household</b> ({bud['size']} customers, {100*bud['response_rate']:.0f} % responded): low income, young children, browses the web shop but buys little. Contacting this
segment as a whole loses money; only about {100*T['by_cluster_share']['Budget-constrained low spenders']:.0f} % of them - recent buyers without children who accepted a past offer - make the list.</li>
</ul>
<p>In short, the people to contact are <b>recent buyers, with a history of accepting our offers, high spending, and typically no children at home</b>. The median targeted customer earns
{T['median_income']:,.0f} (base: {T['overall']['median_income']:,.0f}), spent {T['median_spend']:,.0f} MU with us in two years (base: {T['overall']['median_spend']:,.0f}), last bought {T['median_recency']:.0f} days ago, and
{100*T['share_prev_cmp']:.0f} % have accepted an earlier campaign (base: {100*T['overall']['share_prev_cmp']:.0f} %).</p>

<h3>3. Key risks and assumptions</h3>
<ul>
<li><b>Same product, same economics.</b> The forecast assumes the second campaign offers the same product to the same customer base at 3 MU per contact and 11 MU per sale. A different
product, price or season changes the response rates and the 27 % break-even.</li>
<li><b>History repeats.</b> The model learnt from the pilot. Customers who bought in the pilot may not buy again (saturation), and the "accepted an earlier campaign" signal may weaken.
We estimated the profit on customers the model had not seen during training, but the choice of the cut-off was made on the same data, so the {mu(rec['expected_profit'])} is slightly optimistic -
the lower end of the range ({mu(ci[0])}) is the prudent planning figure.</li>
<li><b>Data quality.</b> We removed 182 duplicate customer records, three impossible birth years and one placeholder income and filled 24 missing incomes; if the operational customer
file differs from the analysed one, the list must be re-scored.</li>
<li><b>Smaller reach.</b> Contacting {rec['contacts']} people means forgoing roughly {P['k']-rec['responders']} buyers who would have accepted. If brand exposure has value beyond this sale, a slightly
wider list (down to a 20 % score) costs little: profit falls slowly beyond the optimum.</li>
</ul>

<h3>4. "Who responds" is not "who responds because of the campaign" - and how to measure the difference</h3>
<p>Our model predicts who will buy <i>after being contacted</i>. Some of those customers - the loyal connoisseurs especially - might have bought anyway; contacting them costs 3 MU and
changes nothing. What the business actually earns from a campaign is the <i>incremental</i> sales it causes (uplift), and that cannot be learnt from the pilot because everyone was
contacted: there is no comparison group. We therefore recommend building a <b>randomised hold-out</b> into the next campaign: among the customers the model selects, randomly withhold
10-15 % (about 40-60 people) and do not contact them. Comparing the purchase rate of the contacted and the withheld groups measures the campaign's true effect; multiplying the
difference by 11 MU per customer and subtracting the contact cost gives the incremental profit, and the same comparison per persona tells us which groups are genuinely persuaded
and which would have bought anyway. The cost is a few forgone sales; the benefit is that the third campaign can be aimed at persuadable customers rather than at sure buyers.</p>

<h3>5. An ethical and privacy concern, and how we address it</h3>
<p>The model uses marital status, children at home and (indirectly) age and education - personal attributes that customers did not provide in order to be profiled, and that can
encode protected characteristics. Targeting by them risks disparate treatment (systematically excluding, say, single parents from offers) and is sensitive under data-protection
rules (lawful basis, transparency, right to object). We propose three safeguards: (1) keep the final targeting rule based on <i>behaviour</i> - recency, spending and past campaign
response, which carry most of the predictive value - and use demographic attributes only to validate that the list is not skewed, dropping them if the profit loss is small;
(2) document the purpose, obtain or confirm consent for marketing use of household data, and give every contacted customer an easy opt-out; (3) review the contacted list for
fairness before sending (share of each demographic group among contacted vs. base) and report that alongside the profit figures.</p>
<p class="small">Supporting analysis: <code>50_case_study.ipynb</code>; segments from <code>50_clustering_Part2.ipynb</code>; data from <code>50_marketing_cleaned.csv</code>.</p>
"""
css = "body{font-size:10pt;line-height:1.33} h3{margin:10px 0 3px 0;font-size:11.5pt} p{margin:3px 0 5px 0} li{margin-bottom:2px} table{margin:6px auto} @page{margin:14mm 15mm 14mm 15mm}"
for scale in [1.0, 0.95, 0.9, 0.86]:
    extra = css + f" body{{font-size:{10*scale:.1f}pt}}"
    ok = to_pdf(html_doc("Memo to the CMO", body, extra), "50_case_study_memo.pdf")
    pages = pdf_pages("50_case_study_memo.pdf")
    print("scale", scale, "pages", pages)
    if pages <= 2:
        break
