# renewal-audit

Replace an object detector and keep its limits on wrong boxes and missed objects.

1. **The threshold, without labels.** Set the score threshold so that the new detector returns as many boxes as the old one.
2. **The proof, with few labels.** A short audit draws images at random and stops as soon as it can decide. A detector that breaks a limit is renewed with at most the probability that you allow, 5% by default.

Python 3.9 or later, NumPy and SciPy. Run the commands in this folder, or install it with `pip install .`.

## Example

`python examples/make_example.py example` writes the boxes of an old and a new detector and the annotations of 2,000 made-up images, in the format of COCO.

Find the new threshold:

```
python -m renewal_audit threshold --old example/old.json --old-threshold 0.45 --new example/new.json
```
```
wanted         4.78 boxes per image
old threshold  0.450: the new detector returns 7.52 boxes per image
new threshold  0.699: it returns 4.78
```

Prove it with labels:

```
python -m renewal_audit audit --truth example/truth.json --new example/new.json --threshold 0.7
```
```
renewed at threshold 0.675 after 50 labelled images
```

The same audit at the old threshold:

```
python -m renewal_audit audit --truth example/truth.json --new example/new.json --threshold 0.45
```
```
refused after 54 labelled images
  0.425: a limit is probably broken
  0.45: a limit is probably broken
  0.475: the budget is unlikely to suffice
```

How far the number of boxes may move, from four numbers of the old certificate:

```
python -m renewal_audit window --wrong 0.14 --missed 0.18 --boxes 4.78 --objects 4.98
```
```
safe numbers  4.43 to 5.48 boxes per image, middle 4.93
```

If the images change too, use the number of boxes from the old certificate (`--number`), and correct it for busier or quieter scenes with `--objects-then` and `--objects-now`.

## In Python

```python
from renewal_audit import Audit, errors_of_image, same_number

threshold = same_number(scores, images=2000, number=4.78)       # scores of all boxes of the new detector

audit = Audit(limits=(0.25, 0.25), delta=0.05, budget=1600)
tried = threshold - 0.025, threshold, threshold + 0.025
for image in drawn_at_random:                                   # label it, then compute its two shares of errors
    if audit.add(errors_of_image(*new_boxes[image], *truth[image], tried)):
        break
print(audit.decision, audit.threshold, audit.labels, audit.why)
```

The guarantee needs images drawn at random, and limits, `delta`, thresholds and the matching rule fixed before the first label. It covers one audit, so run one for each new detector.

## Recompute the results

Unpack `source_data.zip` from https://doi.org/10.6084/m9.figshare.35492716 in this folder.

| Command | What it does |
|---|---|
| `python -m reproduce.rules` | applies every rule for the threshold and counts how often both limits hold |
| `python -m reproduce.audits` | repeats 1,560 audits image by image |
| `python -m reproduce.projects` | repeats the count of public projects that replace their detector; needs the GitHub command line tool, signed in |

Images, annotations and weights are not included. They come from their owners: [COCO](https://cocodataset.org) 2017, [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o), [BDD100K](https://github.com/SysCV/bdd100k-models), [DIOR-R](https://gcheng-nwpu.github.io/) and [DOTA](https://captain-whu.github.io/DOTA/dataset.html) 1.0.

`python -m pytest` runs the tests. The code is under the MIT licence, the source data under CC BY 4.0. Please cite the entry in `CITATION.cff`.
