# Lab notebook

## 2026-12-24 — Φάση 0: ορισμοί των ελέγχων 0.3, 0.5, 0.6 (γραμμένοι πριν τρέξουν)

Κανένα αποτέλεσμα στρατηγικής. Δεδομένα έως 2025-07-31.

- **Μηνιαία σημεία:** οι ημερομηνίες του `c01/equity.csv` του MR (2011-01-03 → 2025-07-01).
  Μήνας i = από d_i έως d_{i+1}.
- **0.3:** ημερήσια returns Close του νέου SPY έναντι του παγωμένου SPY του MR στις κοινές ημέρες.
- **0.5:** σε κάθε d_i αγοράζονται ισοβαρώς όσα point-in-time μέλη έχουν Close στην d_i και
  κρατιούνται έως την d_{i+1}. Μετοχή που σταματά μέσα στον μήνα κλείνει στην τελευταία τιμή.
  Σύγκριση CAGR με RSP στα ίδια σημεία. Χωρίς κόστη.
- **0.6:** diff_i = return MR − return SPY. Κατάσταση = `market_state` στο τελευταίο κλείσιμο
  πριν την d_i. 95% percentile bootstrap (iid μήνες μέσα σε κάθε ομάδα, 5.000 δείγματα, seed 0).
  «Το MR υστερεί περισσότερο σε NARROW» σημαίνει: μέση diff σε NARROW < μέση diff σε όλους τους
  μη NARROW μήνες. Δίνονται και οι συγκρίσεις χωριστά με MIXED και BROAD.

## 2026-12-24 — Εύρημα: numexpr βγάζει λάθος αποτελέσματα

Σε πίνακες 16.314 × 652, `where` και αριθμητική μέσω numexpr 2.14.1 έδιναν 0.0 αντί για NaN σε 9 από 60
επαναλήψεις. Κλείστηκε στο `trend/__init__.py`. Κάθε run της Φάσης 2 προϋποθέτει
`python -m experiments.check_determinism` χωρίς `DIFFERS`.

## 2026-12-24 — Φάση 2: pre-registration

**ΕΡΩΤΗΜΑ.** Είναι το MR + Trend καλύτερο από το MR + SPY (πύλη A), και τουλάχιστον όσο καλό με το SPY (πύλη B);

**ΠΑΡΑΜΕΤΡΟΙ.** `config_locked.py` αμετάβλητο. Συνδυασμοί t01…t06 = (S1,X1), (S1,X2), (S2,X1), (S2,X2),
(S3,X1), (S3,X2), ένα run ο καθένας, 2011-01-01 → 2025-07-31. Snapshot και SPY/RSP με τα sha256 του
`tests/golden/manifest.json`. numexpr κλειστή.

**Ορισμοί όπου το prompt δεν όριζε** (οι 10 «Επιλογές» του `docs/reports/phase-1.md`, εγκεκριμένοι από τον Γιώργο
στις 2026-12-24 πριν από τα runs: «τρέξε τη Φάση 2 όπως είναι»). Οι μικρές θέσεις λόγω μετρητών επιτρέπονται.

**Γνωστό πριν τα runs:** έχει τρέξει debug στο 2012 (μόνο πλήθη, καμία απόδοση) και οι έλεγχοι της Φάσης 0.

**Αντιγραφή του §6:**

## 6. Αξιολόγηση (pre-registered)

**Walk-forward, ίδιος κανόνας με το MR.** Ένα full run ανά συνδυασμό, 2011-01-01 → 2025-07-31. Training 4 έτη, test το επόμενο, για 2015…2024 και 2025-01→07. Επιλέγεται το υψηλότερο training Sharpe σε μηνιαία returns, με ≥ 30 trades. Ισοπαλία (< 0.02): μικρότερο MaxDD, μετά μικρότερο id. Οι test χρονιές ενώνονται σε μία OOS καμπύλη.

**Μηνιαία σημεία:** οι ημερομηνίες του `c01/equity.csv` του MR, ώστε MR, Trend και SPY να μετριούνται τις ίδιες μέρες.

**Χαρτοφυλάκια, μηνιαίο rebalance:**

- `C1` = 50% MR + 50% Trend (OOS καμπύλη)
- `C0` = 50% MR + 50% SPY, το απλό εναλλακτικό

### Πύλη A: «συμπληρώνει το MR» (πρέπει όλα)

1. Sharpe(C1) > Sharpe(C0)
2. MaxDD(C1) ≥ −25%
3. Στους μήνες που ξεκινούν σε `NARROW`, μέση απόδοση του Trend > μέση απόδοση του MR
4. Deflated Sharpe του Trend ≥ 0.90, με N = 6
5. ≥ 150 trades με είσοδο σε test χρονιές

### Πύλη B: «ανταγωνίζεται τον δείκτη»

Sharpe(C1) ≥ Sharpe(SPY).

### Τι σημαίνει κάθε αποτέλεσμα

| Αποτέλεσμα | Συνέπεια |
|---|---|
| A ❌ | Το trend μένει λίστα παρακολούθησης. Καμία νέα αναζήτηση στο 2011–2025. Η Φάση 3 παραλείπεται |
| A ✅, B ❌ | Κοινή αναφορά και forward log. Δεν παρουσιάζεται ως στρατηγική που νικά τον δείκτη |
| A ✅, B ✅ | Κοινή αναφορά και forward log. Απόφαση για πραγματικά χρήματα μόνο μετά από ≥ 12 μήνες forward |

**Αναφέρονται πάντα, χωρίς να αλλάζουν την απόφαση:** 95% διάστημα εμπιστοσύνης για Sharpe(C1) − Sharpe(C0) με block bootstrap (μπλοκ 6 μηνών, 5.000 επαναλήψεις, seed 0) · συσχέτιση μηνιαίων returns MR–Trend · απόδοση ανά έτος και ανά `NARROW/MIXED/BROAD` για MR, Trend, SPY, RSP · πλήθος μηνών ανά κατάσταση · μερίδιο κερδών από τα 10 καλύτερα trades · μέσο ποσοστό επενδεδυμένου κεφαλαίου · αποτέλεσμα με διπλό κόστος (εκτίμηση από τα trades, χωρίς νέο run) · ημερήσιο MaxDD του Trend.

**Όρια που γράφονται σε κάθε αναφορά:** οι ~127 μήνες δίνουν μεγάλη αβεβαιότητα στο Sharpe. Στο snapshot λείπουν ~190 από τα 844 tickers, κυρίως delisted. Όλοι ξέρουμε ήδη ότι οι ηγέτιδες του 2023–2024 κέρδισαν, άρα η ιδέα δεν είναι πλήρως «τυφλή». Πραγματική απόδειξη είναι μόνο το forward log.

## 2026-12-24 — Φάση 2: αποτέλεσμα

**ΑΠΟΦΑΣΗ.** Πύλη A ❌ (κριτήριο 3), πύλη B ❌. Αναλυτικά: `docs/reports/phase-2.md`. Καμία νέα αναζήτηση στο 2011–2025.

## 2026-12-24: Φάση 4, υπόθεση για forward παρακολούθηση (πριν από κάθε forward ημέρα)

- **Υπόθεση:** σε ήρεμη (μεταβλητότητα SPY 60 ημερών < 12%) και ανοδική (SPY > SMA200) αγορά το hype
  πάει καλύτερα από το SPY.
- **Προέλευση:** βρέθηκε εκ των υστέρων στα αποτελέσματα 2015 έως 2025-07. Δεν είναι αποτέλεσμα του πειράματος.
- **Πώς ελέγχεται:** μόνο με τα εικονικά trades (t02 = S1 + X2) από το `FORWARD_START`. Δεν αλλάζει ποιες
  αγορές κάνει το εικονικό χαρτοφυλάκιο.
- **Όριο:** καμία απόφαση πριν από 12 μήνες forward.

## 2026-12-30: Universe expansion, data gate

Question: do the unchanged t02 rules work on the S&P 400 and Nasdaq 100 (outside the S&P 500)?
Result: the data gate failed for both (S&P 400 coverage 80.8%, worst year 65.8%, EWMC unavailable;
Nasdaq 100 coverage 2016 73.7% < 75%). No backtest was run, so there is no pre-registration of runs.
Found after the verdict and not applied: LMCA->FWONA, LMCK->FWONK would lift Nasdaq 100 2016 to 77.6%.
Details: docs/universe/REPORT.md.

## 2026-12-30: forward record of t02 on NEW (written before the first day)

What: paper trading of t02 (S1/X2, unchanged config and engine) on today's S&P 400 and Nasdaq 100 minus
S&P 500, capital 10,000, beside an equal-weight portfolio of the same stocks from the same day.
Script `universe/forward_new.py`, records in `logs/forward_new/`.

**Rule: no conclusion of any kind before 12 months of forward record.** Until then the numbers are
written down and not interpreted: no verdict, no change of rules, no real money, no second variant.
The data-gate verdict stands: no backtest on NEW.
