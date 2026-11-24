---
license: cc-by-4.0
language:
- en
- ml
- hi
multilinguality: multilingual
task_categories:
- text-classification
task_ids:
- multi-class-classification
pretty_name: IndoSmish-Bench
size_categories:
- 1K<n<10K
tags:
- smishing
- phishing
- sms
- spam
- code-mixing
- indic
- malayalam
- hindi
- mteb
configs:
{{CONFIGS}}
---

# IndoSmish-Bench v1

**Three-way SMS classification (ham / spam / smishing) for Indian users, in code-mixed Malayalam–English and
Hindi–English, in both romanized and native scripts.**

Smishing (SMS phishing) research is overwhelmingly English-only: in a systematic review of 48 direct SMS
studies, 36 evaluated English alone ([Babu et al., IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3748986)).
Indian users, however, text in code-mixed registers ("Manglish", "Hinglish") and in native scripts, which is where
detectors trained on English corpora are weakest. IndoSmish-Bench is a small, clean evaluation set for that gap.
It is also available as the `IndoSmishClassification` task in [MTEB](https://github.com/embeddings-benchmark/mteb).

## Subsets

| config | language / script | train (ham / spam / smishing) | test (ham / spam / smishing) |
|---|---|---|---|
{{TABLE}}

Labels: `0 = ham`, `1 = spam`, `2 = smishing` (`label_text` holds the name).

- **ham**: genuine messages, either personal chats or real transactional alerts (OTP, debit/credit, delivery, appointments).
- **spam**: unsolicited bulk promotion; commercial, but not deceptive credential or money theft.
- **smishing**: impersonation or deception to obtain a click, call, OTP/PIN, payment, UPI approval or app install.

## How it was built

1. **Generation (Indic subsets).** Candidates were generated with `openai/gpt-oss-120b` (all Indic subsets) and
   `qwen/qwen3.8-27b` (Hinglish only; a pilot showed it cannot hold Malayalam or native scripts), conditioned on
   a scenario taxonomy per class and, for smishing, on social-engineering levers (authority, urgency, fear,
   reward, familiarity, ...). The generator of every row is recorded in `generator`.
2. **Validity controls.** Hard negatives were requested on purpose: genuine alerts with links and urgency
   (ham), and link-free smishing that uses callbacks, reply-with-OTP or UPI IDs. Organisations and domains are fictional;
   candidates naming real brands were auto-rejected so that brand names cannot act as a class cue. Romanized
   candidates that were not actually code-mixed, wrong-script candidates and near-duplicates (char 4-gram Jaccard
   ≥ 0.6) were removed. A surface-cue probe (URL, phone, currency, length, "!", case) is reported below.
3. **Blind human review.** A native speaker labelled every candidate **without seeing the generator's intended
   class** (keys: ham / spam / smishing / reject; small edits allowed and flagged in `edited`). The human label is
   the gold label; the generator's intent is kept in `generator_label`. Human–generator agreement: {{AGREEMENT}}.
4. **Author-written gold.** {{GOLD}} hand-written Hindi smishing messages (`source = author-written`), test-only.
5. **English reference subset.** Sampled from Mishra & Soni (2022), 10.17632/f45bkkt8pr.1 (CC BY 4.0), with
   mojibake rows and duplicates removed (`source = mishra_soni_2022`).

Splits: per subset and class, up to 32 rows go to `train` (embedding benchmarks such as MTEB fit a light classifier on 8
examples per label); everything else is `test`.

## Validity probe

Macro-F1 on `test`, trained on the full `train` pool (an upper bound on how exploitable the cues are):

| config | surface cues only | char 2–5-gram TF-IDF + LR |
|---|---|---|
{{PROBE}}

## Intended use and limitations

- **Evaluation only.** The set is small, and most of the Indic text is synthetic, though every row was human-verified.
  It measures whether a model *recognises* code-mixed and native-script smishing, not real-world prevalence.
- Synthetic text is cleaner and more uniform than wild SMS. Expect real-world performance to be lower.
- All URLs, phone numbers and organisations are fictional. Do not visit the URLs.
- The smishing texts describe scam *patterns* already common in the wild; they are released to support defensive
  research.

## Citation

```bibtex
@article{babu2026smishing,
  author  = {Babu, Bileesh P. and Yenduri, Gokul and Sidhardh, S. and others},
  title   = {Smishing Detection Beyond English Benchmarks: A Critical Review of Code-Mixed Indic Text and On-Device Language Models},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3748986}
}
```

Maintainer: Sidhardh S ([GitHub](https://github.com/codewithcid)). Code: [codewithcid/indosmish](https://github.com/codewithcid/indosmish) (`bench/`).
