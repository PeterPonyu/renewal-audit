"""The rules that find a replaced detector and its score threshold in the changes of a commit, on small made-up changes."""

from reproduce.projects_rule import names, says_so, swaps, thresholds, touched

CHANGE = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,4 +1,4 @@
-model = YOLO("yolov8n.pt")
-hits = model(frame, conf=0.4)
+model = YOLO("yolov8s.pt")
+hits = model(frame, conf={new})
"""


def test_a_detector_is_replaced():
    assert [w[:3] for w in swaps(CHANGE.format(new=0.4))] == [("app.py", "yolo8n", "yolo8s")]


def test_the_threshold_stays_or_changes():
    gone, came = touched(CHANGE.format(new=0.4))
    assert not gone and not came
    gone, came = touched(CHANGE.format(new=0.25))
    assert list(gone) == [("app.py", "conf", 0.4)] and list(came) == [("app.py", "conf", 0.25)]


def test_what_counts_as_a_threshold():
    assert thresholds("CONFIDENCE_THRESHOLD = 0.5", "a.py") == [("confidence_threshold", 0.5)]
    assert thresholds("confidence: 0.35", "a.yaml") == [("confidence", 0.35)]
    for line in (
        "iou_threshold = 0.5",
        'print(f"{conf:.2f}")',
        "# conf = 0.5",
        'return {"confidence": 0.8}',
        "track_thresh = 0.5",
    ):
        assert thresholds(line, "a.py") == [], line


def test_a_name_must_say_which_weights():
    assert names('model = YOLO("yolo11m.pt")')[0] == ["yolo11m"]
    assert not names('model = YOLO("yolov8n-seg.pt")')[0]
    assert not names('import yolov8 as "yolov8"')[0]


def test_the_message_says_that_a_detector_is_replaced():
    assert says_so("Switch from yolov8n to yolov8s")
    assert not says_so("Add a script that draws the boxes of yolov8n")
