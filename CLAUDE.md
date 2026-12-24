# CLAUDE.md

Trend Scanner v2: δεύτερο, ανεξάρτητο σκέλος δίπλα στον mean-reversion scanner (MR). Αγοράζει ισχυρές
μετοχές του S&P 500 σε ανοδική τάση. Ερώτημα: είναι το **MR + Trend** καλύτερο από το **MR + SPY**;

Πλήρης εντολή: `TREND_SCANNER_PROMPT.md` (δεν αλλάζει). Τη διαβάζεις ολόκληρη σε κάθε session και
κάνεις **μόνο τη φάση που σου ζητήθηκε**.

## Κανόνες (§2, ισχύουν πάντα)

1. **Look-ahead.** Σήμα από το κλείσιμο της προηγούμενης συνεδρίασης, εκτέλεση στο Open. Και για εξόδους βάσει σήματος.
2. **Ημερομηνίες.** Κανένα research run με `end_date` μετά τις `2025-07-31`. Από 2025-08-01 δεν ανοίγει, ούτε «για έλεγχο».
3. **Όχι curve-fitting.** Μόνο οι 6 συνδυασμοί του §5, μία φορά ο καθένας. Αποτυχία → τη γράφεις και σταματάς.
4. **Το MR repo και το `trading-shared-data` είναι μόνο για ανάγνωση.** Bug εκεί → το γράφεις στην αναφορά.
5. **Μία φάση ανά session.** Branch `phase-<N>-<slug>`, push, αναφορά, στάση. Ποτέ push στο main.
6. **Δεν εγκαθιστάς πακέτα** και δεν φτιάχνεις venv χωρίς ερώτηση. Python: `C:\Users\georg\anaconda3\python.exe`.
7. **Μην επινοείς.** Λείπει αρχείο ή κανόνας ασαφής → σταματάς και ρωτάς.
8. **Γλώσσα.** Κώδικας, σχόλια, commits: αγγλικά. Αναφορές: ελληνικά, με τον μηχανισμό σε ένα πραγματικό trade.
9. **Καμία αυτόματη εντολή σε broker.**

**Σταματάς αμέσως** αν: sha256 snapshot δεν ταιριάζει, ένα run > 2 ώρες, ένα test θέλει αλλαγή κριτηρίου.
Τα κριτήρια του §6 τα αλλάζει μόνο ο Γιώργος, και μόνο πριν τη Φάση 2. Το `legacy_v1/` δεν αλλάζει ποτέ.

## Εκτέλεση

```powershell
$env:MR_REPO_PATH = "C:\Users\georg\Desktop\mean-reversion-scanner"
C:\Users\georg\anaconda3\python.exe -m pytest -q
C:\Users\georg\anaconda3\python.exe -m experiments.phase0_checks
C:\Users\georg\anaconda3\python.exe -m experiments.check_determinism
C:\Users\georg\anaconda3\python.exe -m experiments.debug_2012
```

- Παράμετροι μόνο από `config_locked.py`.
- Δεδομένα μόνο μέσω `trend/data.py` (έλεγχος sha256 και κόψιμο στις 2025-07-31). Manifest: `tests/golden/manifest.json`.
- Τα παγωμένα SPY/RSP είναι στο `experiments/output/frozen/` (εκτός git). **Δεν ξανακατεβαίνουν.**
- Η γραμμή t του panel χρησιμοποιεί δεδομένα έως το κλείσιμο t. Η απόφαση της ημέρας t διαβάζει τη γραμμή t−1.
- **numexpr κλειστή** (`trend/__init__.py`): έβγαζε λάθος αποτελέσματα. Μην την ξανανοίξεις.
- Φάση 2: `run_grid --approved` **μόνο** με ρητή έγκριση του Γιώργου, μετά `evaluate`.
