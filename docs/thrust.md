# Available thrust

The thrust model gives the maximum thrust of all engines, in N, for five ratings: take-off, maximum continuous, maximum climb, maximum cruise and idle. It is built from the certified ratings of the engine. Inputs are scalars or NumPy arrays that broadcast.

```python
from aerox.models import build_thrust_model

thrust = build_thrust_model("A320")                     # default engine, CFM56-5B4
thrust = build_thrust_model("A320", engine="V2527-A5")  # an engine option of the record

thrust.max_takeoff(mach=0.2, h=0, dT=15)     # 184 kN, ISA+15
thrust.max_climb(mach=0.6, h=6000)           # 91.0 kN
thrust.max_cruise(mach=0.78, h=11000)        # 45.7 kN
thrust.max_continuous(mach=0.5, h=5000)      # 101.6 kN
thrust.idle(mach=0.6, h=6000)                # 6.7 kN
```

| Input | Unit |
|---|---|
| `mach` | Mach number, 0 or more |
| `h` | pressure altitude, m |
| `dT` | ISA temperature deviation, K (default 0) |

The model has these attributes. Thrust values are per engine, in N.

- `engine`: the engine name from the aircraft record.
- `n_engines`: the number of engines, from the aircraft record.
- `static_thrust`: the sea-level static normal take-off thrust of the variant.
- `continuous_thrust`: the sea-level static maximum continuous thrust.
- `bypass_ratio`: from the ICAO Aircraft Engine Emissions Databank.
- `flat_rating_temperatures`: the break temperatures as ISA deviations in K, `{"takeoff": ..., "continuous": ...}`.
- `correction`: the factor of the maximum climb and maximum cruise ratings that reproduces a published maximum cruise thrust, or 1.
- `cruise_point`: the published point of the correction, or `None`.
- `rating_source`: `"tcds"` (type certificate table), `"icao"` (ICAO databank and defaults) or `"user"`.
- `defaults`: the inputs that use a default value, for example `"takeoff_flat_rating"`.
- `thrust_definition`, `apr_thrust`, `document`: the thrust definition of the sheet (`net`, `ideal` or `unspecified`), the APR take-off thrust if the sheet gives one, and the sheet that gives the ratings.

## Model

thrust = n_engines × F_ref × rating × lapse(Mach, h, BPR) × flat_rating(dT) × correction

Every part is a smooth closed form. There are no tables and no branches, except the tropopause in the ISA atmosphere.

**Reference thrust.** F_ref is the sea-level static normal take-off thrust of the engine variant. For the maximum continuous rating, it is the sea-level static maximum continuous thrust of the variant.

**Ratings.** Take-off is 1. Maximum continuous is the certified maximum continuous thrust (default 0.917 of take-off thrust, the median of the type certificate table), and it is never below maximum climb, because it is the highest rating without a time limit. Maximum climb is 1 − k δ times the take-off level, where δ is the ISA pressure ratio, and maximum cruise is 0.93 times maximum climb. The factor k is 0.10. When the certified maximum continuous thrust is below 0.90 of the take-off thrust (about 30 % of the variants), k is 1 minus that ratio, so that maximum climb at sea level equals the certified maximum continuous thrust. On the 78 published maximum cruise points of engines with a type certificate row, this changes the mean error of the model with its fitted constants from 4.97 % to 5.04 %; the lapse fit and the accuracy table below use k = 0.10. At sea level the maximum continuous rating is the certified value; at cruise altitude maximum climb sets it for about 80 % of the variants (median 5 % above the certified level with the lapse). The factor 0.93 is the assumption of Lents et al. (NASA NTRS 20170000881); on the CFM56 pages the median ratio of maximum cruise to maximum climb is 0.917. Where a sheet prints a maximum continuous thrust above the normal take-off thrust (CF34-1, -3 and -8), the model limits it to the take-off thrust.

**Lapse.** The lapse is a fitted form of the total pressure ratio δ₀ = δ (1 + 0.2 M²)^3.5 and the total temperature ratio θ₀:

lapse = K δ₀ [1 − a M^P − 3 softplus(θ₀ − TR) / (1.5 + M)]

a = A0 + A1 (BPR − 5) δ + A2 (1 − δ)

| Constant | Value |
|---|---|
| A0 | 0.5766 |
| A1 | 0.0304 |
| A2 | −0.1418 |
| P | 0.7589 |
| TR | 0.9515 |

K sets the sea-level static lapse to 1, and θ₀ uses the ISA temperature. The BPR term fades with altitude, and the A2 term changes the Mach coefficient between sea level and cruise altitude. `tools/fit_thrust_lapse.py` fits the five constants by least squares in log space to three groups of data with equal weight:

- 127 published maximum cruise points of 28 engine families (`src/aerox/data/engines/engine_max_cruise.csv`), divided by the cruise and climb factors;
- the sea-level take-off lapse as implemented in OpenAP `thrust.py`, for Mach 0.1 to 0.4 and bypass ratios 4 to 12;
- the Mach-number shape of the maximum-climb thrust of five open engine decks at 15,000 ft and above (`sources/engines/deck-thrust-shapes.tsv`).

Two physical conditions are penalties of the fit: the lapse is not negative, and in the flight envelope (Mach at most 0.45 + 0.45 h / 7,600 m) the thrust at a fixed Mach number does not increase with altitude. `tools/fit_thrust_lapse.py --check` confirms that the constants in `rating.py` are the fit result.

**Mach trend at altitude.** Almost all published cruise points are at Mach 0.80, so they do not set the Mach trend at altitude. The engine decks do. They are the FLOPS decks `turbofan_22k`, `turbofan_28k` and `PAX300_baseline_ENGDEK` and the GASP decks `turbofan_24k_2` and `turbofan_gasp_bwb` of NASA Aviary (Apache License 2.0). The table keeps the ratio of the thrust to the thrust at a reference Mach number at the same altitude, so the deck thrust levels are not used. At 35,000 ft, relative to Mach 0.80:

| Source | Mach 0.60 | 0.70 | 0.75 | 0.85 | 0.90 |
|---|---|---|---|---|---|
| Aviary decks (5) | 0.95 to 0.98 | 0.97 to 0.98 | 0.98 to 0.99 | 1.015 to 1.023 | 1.03 to 1.05 |
| This model, BPR 6 | 0.947 | 0.969 | 0.983 | 1.019 | 1.040 |
| Previous lapse form (a √M) | 0.912 | 0.950 | 0.973 | 1.030 | 1.064 |

For the FLOPS decks, net thrust is gross thrust minus ram drag at the highest power code, which is the climb setting. For the GASP decks, the table uses the maximum climb throttle, and only at 25,000 to 43,000 ft and Mach 0.6 and above: outside that range these decks give negative thrust or a sea-level thrust at Mach 0.8 above the static thrust. Three more Aviary decks are not used: `turbofan_23k_2` is `turbofan_22k` scaled by 1.036, and `turbofan_23k_1` and `turbofan_24k_1` do not reach the maximum climb turbine temperature on their whole grid. The FLOPS decks below 15,000 ft are not in the fit. There, the deck shapes differ from the model by 4.1 % on average and by up to 16 %, and the highest power code of the deck can be the take-off setting. With them in the fit, the Mach trend at 35,000 ft changes by less than 0.005.

The deck engines are design studies, and Aviary does not give their bypass ratio. The fit uses a bypass ratio of 6. With 4 or 10, the ratio at Mach 0.60 changes by 0.001. The N+3 reference engine of NASA/TM-2017-219501 (bypass ratio 24) is a cross-check: its Mach shape differs from the model by 4 % on average and by up to 10 %.

**Flat rating.** Below the break temperature the factor is 1. Above it, the thrust decreases by about 0.7 %/K static and 0.9 %/K at Mach 0.8, with a smooth (softplus) change at the break. The break temperatures come from the type certificate per variant: the take-off break applies to take-off and idle, and the maximum continuous break to the maximum continuous, climb and cruise ratings. When the sheet gives none, the defaults are ISA+15 for take-off and ISA+10 for the other ratings, and `defaults` names them.

**Correction.** For engines with a published maximum cruise thrust, the correction makes the maximum cruise rating equal to the published value at its condition (35,000 ft, Mach 0.80, ISA). It applies to the maximum climb and maximum cruise ratings only, and fades to 1 at sea level in proportion to 1 − δ, so the maximum climb thrust near the ground is the uncorrected value. Take-off and idle have no correction; maximum continuous has it only where maximum climb sets it. With a correction above 1 (for example CFM56-3, 1.04 to 1.06, and CFM56-7B18 to -7B24, 1.04 to 1.28), the maximum climb and maximum continuous thrust at altitude can be above the take-off rating evaluated at the same altitude. The take-off rating is meant for take-off altitudes, and the take-off rating of a derated variant is a limit of that variant, not of the engine.

The correction points are the 25 CFM56 values of the CFM web pages, which define the value as the installed maximum cruise thrust. The other sources in `engine_max_cruise.csv` give a "cruise thrust" without a definition. Their points are used in the lapse fit, but not as corrections.

**Idle.** Idle is 7 % of the take-off thrust at the same flight condition. This value has weak support: no open in-flight idle thrust data was found.

## Engines and data

`build_thrust_model` uses the default engine of the aircraft record, or `engine=` from the record's engine options. The ratings come from `src/aerox/data/engines/engine_ratings.csv`, which `tools/generate_engine_ratings.py` builds from the research table `sources/engines/engine-ratings.tsv`. That table has the take-off thrust, maximum continuous thrust and flat-rating temperatures of 535 engine variants, read from EASA, UK CAA, JCAB and FAA type certificate data sheets. The sheets are listed in `sources/sources.yml`.

Record names match the table names by these rules, in order: an explicit alias (the CFM56-3 sub-models, the TFE731-2 nameplate names TFE731-2-2B and TFE731-2-3B, the RB211-535E4 and -535E4B without the -37 suffix, the FJ44-1AP-21 part number and the military F108-CF-100), the same name without case, spaces, the "RB211" prefix of Trent names and "Mk", and the name with a sub-model suffix such as `/P` or an installation suffix such as `-60`. The test `test_engine_name_matching_is_explicit` lists every pair.

Of the 122 turbofan records, 116 default engines have a type certificate row. The AJ27 uses the ICAO databank for its CF34-10A16. Five records lack engine data, covering four military engines and the D-18T. The F108-CF-100 of the KC-135R uses the CFM56-2B row; that the two engines are the same comes from secondary sources, not from the type certificate. The CF700-2D-2 sheet gives its ratings at 15 °C and no flat-rating temperature, so the 15 °C breaks are an interpretation. The ICAO databank names the HTF7000, HTF7250G and HTF7350 with their certified AS907 models, and the model uses that link.

You can replace the table values:

```python
thrust = build_thrust_model("A320", static_thrust=120e3, bypass_ratio=6.0)
thrust = build_thrust_model("A320", flat_rating_temperatures={"takeoff": 20})
thrust = build_thrust_model("A320", correction=1.0)   # no correction
thrust = build_thrust_model("A124", static_thrust=230e3, bypass_ratio=5.6)
```

With `static_thrust`, the maximum continuous ratio stays that of the table.

## Accuracy

Each reference is reported on its own. "Off" is the model without the correction. The OpenAP column is OpenAP `thrust.py` as published.

| Reference | This model | OpenAP |
|---|---|---|
| CFM56 maximum climb, 35,000 ft, Mach 0.80 (24 models), mean error | off 7.7 %, on 2.5 % | 10.4 % (median 0.91) |
| CFM56 maximum cruise, same condition (23 models), mean error | off 8.0 %, on 0 by construction | 4.1 % (uses the same points) |
| 127 maximum cruise points, leave one family out, mean error | 8.9 % (p10 0.87, p90 1.16) | 11.3 % with its fallback (median 0.91) |
| CFM56-7B18 to -7B27 maximum climb, correction off | 0.77 to 1.08 of CFM | 0.82 to 1.01 |
| Mach shape of five engine decks, 15,000 ft and above, mean error | 1.5 % | not compared |
| Take-off thrust at the break temperature, 537 variants | within 1 % of the rating | not modelled |
| Measured cruise flights, p99 of required / maximum cruise, 23 groups | 0.64 to 1.02 | 0.73 to 1.00 |
| ANP take-off (cross-check only), median | 1.05 | 1.07 |
| ANP maximum climb (cross-check only), median | 1.14 | 0.82 |

The measured-flight bound uses 301,590 cruise intervals of airline flights of 17 aircraft types, in 23 type and engine groups. This data is not part of the repository. For each interval, the required thrust comes from the aerox drag model and the measured state, and it is divided by the available maximum cruise thrust. A ratio above 1 means that the model gives less thrust than the aircraft used. Three groups are at or above 1: the A320 with CFM56-5B4 (1.02), the 737-900 with CFM56-7B26 (1.01) and the A321 with CFM56-5B3 (1.00). Without the correction they are 0.87, 0.96 and 0.83. The CFM56-5B correction is 0.84 to 0.86, so the published maximum cruise values of these engines are lower than the cruise thrust that these fleets use at high altitude. The engine variant of each fleet is not known.

ANP (ECAC Doc 29) coefficients are a cross-check only and were not used in the fit.

## Limits

- **Low-altitude climb.** Maximum climb below 10,000 ft has no reference other than ANP. The model is 14 % above ANP there. The factor 1 − 0.10 δ is weakly supported.
- **Mach trend.** The Mach trend at altitude comes from five design-study engine decks of unknown bypass ratio, not from production engines. The penalty that keeps the thrust from increasing with altitude limits how flat the trend can be.
- **Bypass ratio above 10.** The cruise points have bypass ratios up to about 9, and the take-off lapse goes to 12. The Mach shape of the N+3 reference engine (bypass ratio 24) differs from the model by up to 10 %.
- **Derated variants.** Without a correction, the model is 24 % below the published maximum climb of the CFM56-7B18 and 8 % above that of the CFM56-7B27. CFM publishes the same maximum climb thrust for all CFM56-7B variants, but the model scales the thrust with the take-off rating of each variant.
- **Idle.** 7 % of take-off thrust, without supporting data.
- **Engines with defaults.** Models from the ICAO databank have a default maximum continuous ratio and default break temperatures. The bypass ratio comes from the ICAO databank; a type certificate variant without an ICAO entry uses the median of its engine family. An engine outside the databank uses a value from `engine_bypass_ratios.csv`, and `defaults` names it as `"bypass_ratio_of_literature"` (CFE738, HF120, PW617F-E, PW535E, FJ44, CFM56-2B) or `"bypass_ratio_estimate"` (FJ33-5A, no published value found; PW545A and CF700-2D-2, from an encyclopedia only). The published FJ44 values disagree between sources (for example 2.1 and 4.1 for the FJ44-2A); the file records the choice. Except the CFM56-2B, these engines have bypass ratios of 1.8 to 4.1, below the range of 4 to 12 of the lapse fit. One unit of bypass ratio changes the thrust by about 1 % at take-off speeds and less at altitude.
- **Take-off and APR.** The model uses the normal take-off rating. The APR (automatic power reserve) thrust of 50 variants is in `apr_thrust` as data only. The CF6-80E1A4/B take-off value is a thrust bump rating, equal to the CF6-80E1A3 take-off thrust.
- **Net and ideal thrust.** The sheets define thrust in different ways: net installed thrust (Rolls-Royce), ideal thrust (PW4000, V2500, PW800 and PW1100G/1400G, partly by interpretation of the sheet wording), or no definition. The model uses the values as printed and does not convert between definitions.
- **Sources.** The PW4000-112 rows come from FAA TCDS E46NE Revision 9 (2026). PW4090D and PW4098 are withdrawn from that type certificate and have no rating. For the PW1130G-JM maximum continuous thrust, UK.TC.E.00127 Issue 04 prints the PW1133G-JM value (145.81 kN). FAA TCDS E00087EN, EASA TCDS IM.E.093 and JCAB TADS 756 print 135.27 kN, and the table uses 135.27 kN.

## Math backends

For optimization and automatic differentiation, `thrust.thrust(rating, mach, h, dT=0, xp=np)` returns the total thrust of a rating in N, for any array backend `xp` that has `exp`, `log`, `sqrt` and `maximum` (or `fmax`, as in CasADi). `rating` is one of `"takeoff"`, `"max_continuous"`, `"max_climb"`, `"max_cruise"` and `"idle"`. The function does not check its inputs.

```python
import casadi
import jax.numpy as jnp

thrust.thrust("max_climb", 0.78, 10500.0, 12.0, xp=jnp)
mach, h = casadi.SX.sym("mach"), casadi.SX.sym("h")
thrust.thrust("max_cruise", mach, h, xp=casadi)
```

The softplus terms use `log(1 + exp(x))`. They are exact for the inputs of aircraft operation, but they overflow in 32-bit floats for temperature deviations above about 80 K over the break.
