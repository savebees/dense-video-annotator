from collections import Counter

from videocap.eval import _f1, _tokens, evaluate_record


def _record():
    caption = "A rabbit hops across the field."
    return {
        "schema_version": "videocap/v0.2",
        "video_id": "demo",
        "duration_ms": 10_000,
        "captions": {
            "short": "A rabbit hops.",
            "main_object": "The rabbit hops across a field.",
            "background": "A green field.",
            "camera": "A wide shot.",
            "detailed": caption,
        },
        "events": [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": 10_000,
                "evidence_frames_ms": [0, 10_000],
                "caption": caption,
            }
        ],
    }


def test_cjk_text_is_tokenized_per_character_without_splitting_latin_words():
    assert _tokens("兔子 rabbit，奔跑") == Counter(
        {"兔": 1, "子": 1, "rabbit": 1, "奔": 1, "跑": 1}
    )


def test_cjk_f1_does_not_collapse_whole_clauses():
    left = "大兔子在昏暗的洞穴中醒来，走进明亮的草地。"
    right = "大兔子在昏暗的洞穴中醒来，走进明亮的草地，望向天空。"

    assert _f1(left, right) > 0.7


def test_evaluate_record_accepts_an_identical_annotation():
    record = _record()

    report = evaluate_record(record, record)

    assert report["accepted"] is True
    assert report["metrics"]["global_caption_f1"] == 1.0
    assert report["metrics"]["event_boundary_iou"] == 1.0
    assert report["metrics"]["hallucination"] == 0.0
