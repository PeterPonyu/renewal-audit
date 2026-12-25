"""Finds in the changes of one commit the lines in which one detector takes the place of another, and the score thresholds that the commit touches."""

import re
from collections import Counter
from difflib import SequenceMatcher

NO_FILE = re.compile(
    r"(?i)(\.(md|markdown|txt|rst|ipynb|lock|svg|html?|csv|tsv|log|pdf|po|tex|sha256|patch|diff)$|(^|/)(readme|changelog|license|package-lock\.json|requirements[^/]*)($|[./])|(^|/)tests?/|(^|/)test_|_test\.)"
)
OTHER = re.compile(
    r"(?i)[\w\-\.]*?[\-_](seg|pose|cls|obb|world\w*|yoloe|face|oiv7?|hand|kpt|keypoint|classif|classify|depth|sem)(?![a-z])"
)
NAMES = [
    (
        "yolo",
        re.compile(
            r"(?i)(?<![a-z0-9])yolo[\-_ ]?v?(3|4|5|6|7|8|9|10|11|12|13|26)((?:[\-_]?(?:tiny|spp|csp|x|w6|e6e|e6|d6))|[\-_]?[ntsmblxce])?(6)?(u)?(?![a-z0-9])"
        ),
    ),
    ("yolox", re.compile(r"(?i)(?<![a-z0-9])yolox[\-_](nano|tiny|s|m|l|x|darknet)(?![a-z0-9])")),
    ("yolonas", re.compile(r"(?i)(?<![a-z0-9])yolo[\-_]?nas[\-_](s|m|l)(?![a-z0-9])")),
    (
        "rtdetr",
        re.compile(
            r"(?i)(?<![a-z0-9])rt[\-_]?detr[\-_]?(v2|v4)?[\-_](l|x|s|m|r18|r34|r50|r101|r18vd|r34vd|r50vd|r101vd)(?![a-z0-9])"
        ),
    ),
    (
        "rfdetr",
        re.compile(
            r"(?i)(?<![a-z0-9])rf[\-_]?detr[\-_]?(nano|small|medium|base|large|xlarge|2xlarge|n|s|m|b|l)(?![a-z0-9])"
        ),
    ),
    (
        "dfine",
        re.compile(
            r"(?i)(?<![a-z0-9])d[\-_]?fine[\-_](n|s|m|l|x|nano|small|medium|large|xlarge)(?![a-z0-9])"
        ),
    ),
    (
        "detr",
        re.compile(
            r"(?i)(?<![a-z0-9\-_])(?:conditional-|deformable-|dab-)?detr-(?:resnet|r)-?(50|101)(-dc5)?(?![a-z0-9])"
        ),
    ),
    ("yolos", re.compile(r"(?i)(?<![a-z0-9])yolos-(tiny|small|base)(?![a-z0-9])")),
    (
        "torchvision",
        re.compile(
            r"(?i)(?<![a-z0-9])(fasterrcnn_resnet50_fpn(?:_v2)?|fasterrcnn_mobilenet_v3_large(?:_320)?_fpn|retinanet_resnet50_fpn(?:_v2)?|fcos_resnet50_fpn|ssd300_vgg16|ssdlite320_mobilenet_v3_large)(?![a-z0-9])"
        ),
    ),
    (
        "tensorflow",
        re.compile(
            r"(?i)(?<![a-z0-9])(ssd_mobilenet_v[123][\w]*|ssd[\-_]resnet[\w]*|faster_rcnn_[\w]+|efficientdet[\-_]?(?:lite|d)\d|centernet_[\w]+)(?![a-z0-9])"
        ),
    ),
]


def detector(match, family):
    """A name that says which weights are meant, or None for the family alone."""
    t = match.group(0).lower().replace("_", "-").replace(" ", "")
    if family != "yolo":
        return re.sub(r"^rt-?detr-?", "rtdetr-", re.sub(r"^rf-?detr-?", "rfdetr-", t))
    v, size, six, u = (
        match.group(1),
        (match.group(2) or "").lower().strip("-_"),
        match.group(3) or "",
        "u" if match.group(4) else "",
    )
    if not size and v not in ("3", "4", "7"):
        return None
    if size and len(size) == 1:
        if size not in {
            "5": "nsmlx",
            "6": "nsmlt",
            "7": "x",
            "8": "nsmlx",
            "9": "tsmce",
            "10": "nsmblx",
            "11": "nsmlx",
            "12": "nsmlx",
            "13": "nslx",
            "26": "nsmlx",
        }.get(v, ""):
            return None
        return f"yolo{v}{size}{six}"
    return f"yolo{v}" + (f"-{size}" if size else "")


def names(line):
    """Detectors named in a line of code, and the line with the string around each name replaced. Lines that are only a comment, or that neither quote nor assign the name, do not count."""
    found, spans = [], []
    if re.match(r"\s*(#|//|\*|/\*|<!--|--\s|;)", line):
        return None, line
    for family, rule in NAMES:
        for m in rule.finditer(line):
            if OTHER.match(line, m.end()):
                return None, line
            d = detector(m, family)
            if d and not any(a < m.end() and m.start() < b for a, b in spans):
                found.append(d)
                spans.append((m.start(), m.end()))
    wide = []
    for a, b in sorted(spans):
        while a > 0 and line[a - 1] not in " \t\"'`=:(,[{<>":
            a -= 1
        while b < len(line) and line[b] not in " \t\"'`),]}<>;:":
            b += 1
        if wide and a <= wide[-1][1]:
            wide[-1][1] = max(b, wide[-1][1])
        else:
            wide.append([a, b])
    masked = line
    for a, b in reversed(wide):
        masked = masked[:a] + "§" + masked[b:]
    if found and not re.search(r'(["\'`])§\1|[=:]\s*§\s*([,;#}]|//|$)|§\)', masked):
        return None, line
    return found, masked


def plain(masked):
    t = re.sub(r"(\s#|//|/\*).*$", "", masked)
    return re.sub(r"\s+", " ", re.sub(r"\d+(\.\d+)?|\.\d+", "0", t)).strip().strip(",;")


KEY = re.compile(
    r"(?i)([\w\-]*(?:conf(?!ig|irm|lict|orm)|score|thres|thr\b|_thr)[\w\-]*)([^\n]{0,60}?)(?<![\w.\-])(0?\.\d+|1\.0+)(?:f(?!\w))?(?![\w]|\.\d|\s*[+*/]|\s*-\s*[\w(])"
)
NOT = re.compile(
    r"(?i)(iou|nms|overlap|track|match|mask|similar|ocr|text|whisper|speech|audio|face|recogn|keypoint|kpt|pose|motion|blur|bright|area|dist|ratio|learning|lr0|momentum|sleep|time|color|font|alpha|visib)"
)


SHOWN = re.compile(r'(?i)["\'](conf|confidence|score|confidence_score)["\']\s*:\s*$')


def thresholds(text, path=""):
    """Score thresholds in a text: (name, value). A quoted "confidence": 0.8 inside a program is a result, not a threshold; in a configuration file it is one."""
    out, program = [], not re.search(r"(?i)(\.(ya?ml|json|toml|ini|cfg|conf|properties)|\.env[\w.]*)$", path)
    for line in text.split("\n"):
        if len(line) > 600:
            continue
        code = re.sub(r"(^\s*(#|//|\*)|\s#\s|\s//\s).*$", "", line)
        at = 0
        while m := KEY.search(code, at):
            if NOT.search(m.group(1)) or NOT.search(m.group(2)):
                at = m.end(1)
                continue
            v = float(m.group(3))
            at = m.end()
            if m.group(3)[0] == "." and code[m.start(3) - 1] in ":%":
                continue  # a number format such as {conf:.2f}
            if program and SHOWN.search(code[: m.start(3)]):
                continue
            if 0 < v < 1:
                out.append((m.group(1).lower().strip("-_"), v))
    return out


def files(diff):
    """Source and configuration files of a diff with their hunks: (path, [(removed lines, added lines)])."""
    path, hunks, cur = None, [], None
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            if path:
                yield path, hunks
            path, hunks, cur = None, [], None
        elif line.startswith("--- ") and cur is None:
            old = line[4:]
        elif line.startswith("+++ ") and cur is None:
            new = line[4:]
            path = new[2:] if new.startswith("b/") and old.startswith("a/") else None
            if path and NO_FILE.search(path):
                path = None
        elif line.startswith("@@"):
            cur = ([], [])
            hunks.append(cur)
        elif cur is not None and line[:1] == "-":
            cur[0].append(line[1:])
        elif cur is not None and line[:1] == "+":
            cur[1].append(line[1:])
    if path:
        yield path, hunks


def swaps(diff, close=0.6):
    """Replacements of one detector by another: (path, old, new, removed line, added line)."""
    out = []
    for path, hunks in files(diff):
        for gone, came in hunks:
            b = [(line, *names(line)) for line in came if len(line) < 600]
            for line in gone:
                if len(line) >= 600:
                    continue
                f, mask = names(line)
                if not f or len(set(f)) != 1:
                    continue
                best = None
                for other, g, mask2 in b:
                    if not g or len(set(g)) != 1 or g[0] == f[0]:
                        continue
                    r = SequenceMatcher(None, plain(mask), plain(mask2), autojunk=False).ratio()
                    if r >= close and (best is None or r > best[0]):
                        best = (r, g[0], other)
                if best:
                    out.append((path, f[0], best[1], line.strip(), best[2].strip()))
    return out


def touched(diff):
    """Score thresholds in the removed and in the added lines, over all source files of the commit."""
    a, b = Counter(), Counter()
    for path, hunks in files(diff):
        for gone, came in hunks:
            a.update((path, *t) for t in thresholds("\n".join(gone), path))
            b.update((path, *t) for t in thresholds("\n".join(came), path))
    return a - b, b - a


_NAME = r"(?:yolo[\-_ ]?v?\d+[a-z]?|rt-?detr|rf-?detr|d-?fine)"
_TITLE = re.compile(
    r"(?is)\b(switch|upgrad|chang|replac|swap|migrat|mov|updat|bump|downgrad|us(e|ing)|default)\w*\b.{0,80}?"
    + _NAME
)
_PAIR = re.compile(r"(?is)" + _NAME + r"\S*\s*(->|→|to|=>|with|by)\s*\S*?" + _NAME)


def says_so(message):
    """The title has a word for a replacement before the name of a detector, or the message says "A to B"."""
    return bool(_TITLE.search(message.split("\n")[0]) or _PAIR.search(message))
