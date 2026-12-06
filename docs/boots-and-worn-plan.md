# Boots detection and "worn, by this worker" — plan

Two gaps in what the server decides, found in the #60 phone tests (December 2026).
Both are about the model and the rules, not the app.

1. **Boots are often missed.** A worker in boots gets NEEDS_REVIEW, so the
   Gemini second opinion decides, at a cost per check.
2. **An item counts wherever it is in the photo.** A hardhat held in the hand,
   or worn by someone in the background, passes the check. A bare-headed
   worker in the background can fail it.

The worn check comes first, then boots (§5), and both are measured on one
shared test set (§3).

## 1. Boots

### What we see

- The served model (`yolo11l`, October retrain) scores boots **AP50 0.613**
  (`models/yolo11l_ppe_best.metrics.json`), the second weakest item after masks.
- On the 108 test photos labelled with a hardhat, a vest and boots, it finds
  boots in 63%, and the general labor verdict is 58 PASS and 50 NEEDS_REVIEW.
- On a phone check of a worker in black boots (check 16), `cli.py probe` gave
  boots **0.11**, "noise only", and less at imgsz 960 and 1280. Neither a lower
  threshold nor a larger input size reaches it.

### Why: most photos of workers carry no boots label

Training has 52,469 photos from four sources. Only one of them labels footwear
(`ppe_annotation`, through its `shoes` class):

| Source | Training photos | Label boots | With a hardhat or vest but no boots label |
|---|---|---|---|
| `ppe_combined` | 35,122 | never | 18,684 |
| `kaggle_ppe` | 8,415 | never | 8,380 |
| `ppe_annotation` | 8,603 | 2,250 photos | 4,039 |
| `construction_safety` | 329 | 3 photos | 157 |

Many of the photos in the first two rows show workers' feet. Unlabelled, they teach
the model that boots are background. It is the same fault that held back vests
before the October retrain, when one source's vests went unlabelled.

The current model can't fill the gap itself. On 1,000 sampled training photos
from `ppe_combined` and `kaggle_ppe`, it found boots in **none**, even at 0.25,
though a spot check of 16 of them showed feet in about a third. It learned to ignore boots in exactly
those photos. The 63% figure above comes from photos in the style of the one
source that labels boots, so it flatters the model.

### The fix: label the missing boots, then retrain

1. **Pick the tool that suggests boot boxes (go/no-go, about a day).** Use an
   open-vocabulary detector, YOLO-World from the same `ultralytics` package,
   prompted with "boot" and "shoe". Score it on `ppe_annotation`'s validation
   photos, where boots are labelled. Go if it finds at least 80% of the
   labelled boots with at least 85% precision. If it fails, use Gemini's box
   output on the same photos instead. These are public dataset photos, not
   workers' photos, so sending them is a cost question, not a privacy one.
2. **Suggest boxes on the ~31,000 unlabelled photos** (`ppe_combined`,
   `kaggle_ppe`, and `ppe_annotation`'s photos without boots). Accept those
   above a confidence set in step 1.
3. **Review every suggested box** through a paid labelling service (§5, 3):
   accept, adjust or reject each, and add any boots the tool missed in those
   photos. Accuracy comes before cost, so no suggestion is kept unreviewed.
   Harshit then checks a random 500 of the reviewed photos; if fewer than 95%
   are right, the batch goes back to the service.
4. **Retrain `yolo11l`** on the H100 machine with the same settings as in
   October, and run the benchmark.
5. **Swap in the new model only if** boots improve on the field set (§3) and no
   other item drops by more than one point of AP50 on the test split or the
   field set.

**Fallback** if labelling stalls: for photos from sources that never label
boots, train with the boots loss switched off, so they no longer count as
"no boots". That needs custom loss code in `ultralytics`, and the model then
learns boots only from the 2,250 labelled photos.

The same steps fit vests. `no_vest` is still the weakest class (AP50 0.268),
and one labelling pass can cover both.

### Until then

Keep the Gemini second opinion on (`PPB_GEMINI_VERIFY=true`, the default).
It turns a missed boot into PASS when it can see the boots. Watch how often
it's called: while boots are weak, they cause most of the calls.

## 2. "Worn, by this worker"

### What we see

- **Held, not worn.** Test photo `66_776_…` shows a worker holding his hardhat
  at his side. The model finds the hardhat in his hand (0.54) and no
  `no_hardhat` on his bare head, so the verdict is **PASS**.
- **Someone else's gear.** In check 16, one of the two hardhats counted (0.70)
  was on a worker crouching in the background. Had the worker being checked
  been bare-headed, that helmet would have satisfied the rule.
- **Someone else's violation.** The rules fail a check when `no_hardhat` or
  `no_vest` is seen anywhere ("at least one visible person lacks the item"), so
  a bare-headed passer-by fails the worker being checked.

The rules in `src/inference/compliance.py` look only at which classes appear,
not where they appear or on whom. Gemini's worn / not-worn check runs only on
items the model didn't find, so it never sees these cases.

### The fix: tie each item to the worker's body

Add a pose model next to the PPE model. It's an off-the-shelf `ultralytics`
pose model trained on COCO, with no training of ours. It finds each person
and 17 body points: eyes, ears, nose, shoulders, wrists, hips, knees and
ankles.

1. **The worker being checked** is the largest person in the photo (§5, 2);
   the app already asks for "your full body in frame". If two people are about
   equally large, the result is NEEDS_REVIEW with "one person per photo".
2. **An item counts only on the matching part of that person:**

   | Item | Must sit on |
   |---|---|
   | hardhat, `no_hardhat` | the head (eyes, ears, nose, and the space above them) |
   | safety_vest, `no_vest` | the torso (shoulders to hips) |
   | boots | the ankles |
   | gloves | the wrists |
   | goggles, mask, face_shield | the face |

   Other people's items and violations are ignored, in both directions.
3. **An item seen, but not on that body part,** is treated as not found, with a
   reason such as "hardhat seen, but not on your head". The check becomes
   NEEDS_REVIEW and Gemini makes the final call (§5, 1): "worn" makes it PASS,
   "not worn" makes it FAIL. A pose mistake can't produce a FAIL on its own.
4. **A body part out of frame** (feet cut off, head turned away) makes that
   item NEEDS_REVIEW, as missing feet already do for boots.

**Where it goes:**
- `src/inference/detector.py` runs the pose model;
- `compliance.py` matches items to body parts before applying the job's
  requirements;
- the detection response marks each box as on the worker or not, so the app
  can draw other boxes greyed out;
- `cli.py probe` shows the matching.

**Rollout:** a runtime setting, `worn_check` = `off` / `shadow` / `on`, like
`worker_auth`. In `shadow`, the server logs the verdict the check would have
changed, without changing it. Run it on the field set and a few days of real
checks, then switch to `on`.

The extra model adds some time to each check; measure it on the server's GPU
during the shadow run.

**Not chosen: training "worn" and "not worn" classes.** Every hardhat in
the training data would need relabelling, and it still wouldn't answer whose
item it is.

## 3. A field test set, needed by both

The test split shares the training data's gaps. It hardly ever has boots
labelled in `ppe_combined`-style photos, and nothing in it is "held, not
worn". So build a separate set of about 300 photos, with every item labelled,
and with the worker being checked marked:

- about 200 test-split photos of full-body workers, fully relabelled;
- about 100 staged photos from a site, taken with the consent of the people in
  them:
  - a hardhat in the hand or on the ground;
  - a vest held or over an arm;
  - a compliant worker with a bare-headed person behind them;
  - feet in and out of frame;
- later, photos workers agreed to keep for training (`cli.py photos export
  --consented`), once the privacy review has passed and the app is in use.

Report boots recall and precision, and the share of verdicts that are right,
on this set for every model or rules change.

## 4. Order and effort

The day counts are estimates.

| Step | What | Who | Effort |
|---|---|---|---|
| 1 | Field set (§3) | Harshit, Priyanka for the staged photos | 2–3 days |
| 2 | Worn check in `shadow` (§2) | Harshit (server), Priyanka (greyed boxes in the app and dashboard) | 3–4 days |
| 3 | Worn check `on` after the shadow run | Harshit | 1 day + a few days observing |
| 4 | Boots go/no-go on the box-suggestion tool | Harshit | 1 day |
| 5 | Boots labels: suggestions, paid review of every box, Harshit's 500-photo check | Harshit, paid labelling service | 1–2 days + the service's turnaround |
| 6 | Retrain, compare, swap | Harshit | 2 days + training time |

The worn check comes first. It needs no training, it fixes wrong PASS and wrong
FAIL verdicts, and its body-point matching also covers boots on the feet when
the new model arrives.

## 5. Decisions (Harshit, 2026-12-07)

| Question | Decision |
|---|---|
| 1. An item is seen, but not worn by the worker. | **NEEDS_REVIEW, and Gemini makes the final verdict.** "Worn" gives PASS, "not worn" gives FAIL (§2, 3). |
| 2. How is the worker being checked chosen? | **The largest person in the photo** (§2, 1). |
| 3. Who reviews the boots boxes? | **A paid labelling service is approved.** Accuracy comes before cost: every suggested box is reviewed, with Harshit's 500-photo check on the result (§1, step 3). |
| 4. Which comes first? | **The worn check, then boots** (§4). |
