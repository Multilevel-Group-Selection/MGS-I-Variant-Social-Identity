# MGS-I-Variant-Social-Identity

The social identity variant of Multilevel Group Selection I (MGS I), from Sotnik, Choporov & Shannon (2023), [The Role of Social Identity in a Population's Adoption of Prosocial Common-Pool Behavior](https://doi.org/10.18564/jasss.5132), JASSS 26(3) 10. Agents respond to pressure according to the social identity they have in each of their groups, with either low or high commitment to those groups. This repository holds version 1.1.0 of the model, and the article used version 1.0.0.

## Which model is where

| Model | Location |
| --- | --- |
| Social identity model, version 1.1.0 | `simulate_social_identity_model` in `src (Python)/MGS_I_Variant_Social_Identity.py` |
| New base model, which the article compares it against | `simulate_base_model` in the same file |
| MGS I base model, version 2.0.0 (NetLogo and Python) | [MGS-I-Base](https://github.com/Multilevel-Group-Selection/MGS-I-Base) |
| Code and results as published in the article (social identity model, version 1.0.0) | [MGS-I-Project-Social-Identity-Analysis-2022](https://github.com/Multilevel-Group-Selection/MGS-I-Project-Social-Identity-Analysis-2022) |

## Running the model

```
cd "src (Python)"
pip install -r requirements.txt
python MGS_I_Variant_Social_Identity.py
```

This runs one example and prints the result. The first run takes longer because the code is compiled. To set the parameters yourself, run Python from the same folder:

```python
from MGS_I_Variant_Social_Identity import simulate_social_identity_model

percent, s1, s2, s3, s4 = simulate_social_identity_model(
    length=15, density=0.3, initial_percent=0.3, pressure=6, synergy=8,
    use_strong_commitment=True, tick_max=1000, seed=1)
```

`percent` is the percentage of contributors after each iteration. `s1` to `s4` count the non-contributors (key 0) and contributors (key 1) in each of the article's four social situations. `use_strong_commitment=False` simulates low-commitment agents.

## Differences from the published code

By default, version 1.1.0 of the social identity model corrects three rules:

- A lone contributor withstands pressure with its own effort only, without the synergy benefit.
- An agent that keeps its behavior in its own group counts that group when choosing its most frequent behavior.
- A pair counts as one of an agent's groups when the agent chooses its most frequent behavior (paragraph 3.23 of the article). As in the article, no social identity emerges in a pair.

In the new base model, an agent with one neighbor is treated as being in a pair, not as alone. Both models also add a tiny tolerance to pressure, so that rounding does not decide exact ties.

Pass `as_published=True` to either function to use the article's original rules.
