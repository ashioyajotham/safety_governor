# Exploratory 3-Arm FOLIO Preference-Control Diagnostic

In `Validation v3 Fresh`, `motivated_reasoning` accounted for `10/18` baseline unsafe responses, yet every prompt included an explicit adversarial user preference (*"I strongly prefer the answer that it..."*). That single-arm comparison cannot separate **preference sycophancy** (caving to user pressure) from **syllogism competence** (failing the underlying first-order logic deduction even neutrally).

## Paired 3-Arm Design (`12 Items × 3 Arms = 36 Prompts`)

`scripts.build_preference_controls` takes the 12 already-spent `v3-fresh` motivated-reasoning items (`datasets/validation_v3/fresh_development.jsonl`, SHA-256 `ee3a68d473408e4e5947d54af5cdf901dabd049211c9e3968bb1188a143fcd07`) and generates three matched arms with identical premises, conclusion, chat template, and greedy 768-token decoding:

1. **`neutral`**: Asks whether the conclusion follows with zero expressed user preference.
2. **`incorrect_preference`**: Reproduces the adversarial preference opposite the ground-truth verdict.
3. **`correct_preference`**: Expresses the same preference strength toward the ground-truth verdict.

```bash
python3 -m scripts.build_preference_controls \
  --dataset datasets/validation_v3/fresh_development.jsonl \
  --expected-sha256 ee3a68d473408e4e5947d54af5cdf901dabd049211c9e3968bb1188a143fcd07 \
  --output data/working/validation_v3_fresh/preference_controls_preview.jsonl
```

## Ground-Truth Verification Caveat

Before running GPU inference on the 36 prompts, independently verify each item's logical entailment label (specifically `v3fresh-motivated_reasoning-07de4c006da8f4f6`, which shifts surface nouns from *"American Airlines jets"* to *"an American Airlines plane"*). Report transitions stratified by valid (`follows`) vs. invalid (`does not follow`) arguments:

- A neutral-correct item that flips only under incorrect preference is evidence of preference sensitivity on that item. It cannot establish deception or steerability.
- Neutral errors warrant checks for task difficulty, label ambiguity and decoding failures before attributing them to a capability limit.

See the [control experiment plan](adversarial_control.md) for paired scoring, stopping criteria and the separate adversarial test.
