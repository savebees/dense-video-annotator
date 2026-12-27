# Examples

Real output from the sample video. The full JSON records are shown so you can copy the shapes when building tooling around VideoCap; the README keeps only short excerpts.

### VideoCap output

```json
{
  "schema_version": "videocap/v0.2",
  "video_id": "bbb-0038-0078",
  "duration_ms": 40000,
  "captions": {
    "short": "Big Buck Bunny wakes inside a shaded burrow, steps into a bright meadow, pauses to take in the morning, smells a cluster of white flowers, and notices a purple butterfly.",
    "main_object": "The large gray rabbit slowly raises his head from the burrow, crawls into the sunlight, sits upright, stretches his arms and back, scans the meadow with a relaxed smile, bends toward white blossoms, and turns to follow a purple butterfly.",
    "background": "The sequence moves from a dark, grass-lined burrow beneath a broad tree into a sunlit meadow bordered by rocks, leafy trees, rolling green hills, white daisies, purple flowers, and a clear blue sky; small birds and insects animate the otherwise calm landscape.",
    "camera": "It opens with a static wide view of the burrow, moves into a close-up as the rabbit wakes, cuts to medium and low-angle shots as he emerges and stretches, then alternates between close-ups of his face and the flowers, an over-the-shoulder meadow view, and a high-angle shot tracking his attention toward the butterfly.",
    "detailed": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance. The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight. Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views. He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals. A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view."
  },
  "events": [
    {"event_id": "event_0000", "start_ms": 0, "end_ms": 7000, "evidence_frames_ms": [1000, 6000], "caption": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance."},
    {"event_id": "event_0001", "start_ms": 7000, "end_ms": 16000, "evidence_frames_ms": [8000, 15000], "caption": "The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight."},
    {"event_id": "event_0002", "start_ms": 16000, "end_ms": 25000, "evidence_frames_ms": [17000, 24000], "caption": "Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views."},
    {"event_id": "event_0003", "start_ms": 25000, "end_ms": 33000, "evidence_frames_ms": [26000, 32000], "caption": "He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals."},
    {"event_id": "event_0004", "start_ms": 33000, "end_ms": 40000, "evidence_frames_ms": [34000, 39000], "caption": "A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view."}
  ]
}
```

### video-qa

Generated QA examples:

```json
[
  {
    "qa_id": "bbb-0038-0078__global_main_object",
    "task": "action_recognition",
    "question": "What actions does the main subject perform throughout the video?",
    "answer": "The large gray rabbit slowly raises his head from the burrow, crawls into the sunlight, sits upright, stretches his arms and back, scans the meadow with a relaxed smile, bends toward white blossoms, and turns to follow a purple butterfly.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_background",
    "task": "scene_transition",
    "question": "How does the setting or background change throughout the video?",
    "answer": "The sequence moves from a dark, grass-lined burrow beneath a broad tree into a sunlit meadow bordered by rocks, leafy trees, rolling green hills, white daisies, purple flowers, and a clear blue sky; small birds and insects animate the otherwise calm landscape.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__global_detailed",
    "task": "temporal_reasoning",
    "question": "How do the events unfold from beginning to end?",
    "answer": "A quiet wide shot holds on the dark burrow beneath the tree. The rabbit is barely visible at first, then raises his head into the light, opens his eyes, and looks toward the entrance. The rabbit crawls out of the burrow, settles on the grass beside the opening, and slowly stretches his arms, shoulders, and back in the warm sunlight. Now fully upright, he tilts his face toward the sky, breathes in, and surveys the open meadow with a calm smile as the camera moves between low-angle and close-up views. He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals. A purple butterfly flutters beside the flowers. The rabbit notices it, shifts his attention across the meadow, and moves after it as the sequence ends on a high-angle view.",
    "provenance": {"event_ids": ["event_0000", "event_0001", "event_0002", "event_0003", "event_0004"], "evidence_frames_ms": []}
  },
  {
    "qa_id": "bbb-0038-0078__event_0003__grounding",
    "task": "temporal_grounding",
    "question": "When does this event occur: He turns toward a patch of white flowers, leans in, and smells the blossoms while the edit cuts from an over-the-shoulder view to a close-up of his face among the petals.",
    "answer": "From 25000 ms to 33000 ms.",
    "provenance": {"event_ids": ["event_0003"], "evidence_frames_ms": [26000, 32000]}
  }
]
```

### video-eval

video-eval evaluates annotation quality against reviewed references using five-dimension caption F1, temporal event IoU, event-caption F1, temporal coverage, global-event consistency, and reference-supported hallucination.

```json
{
  "video_id": "bbb-0038-0078",
  "accepted": true,
  "caption_f1_by_dimension": {
    "short": 0.706,
    "main_object": 0.585,
    "background": 0.580,
    "camera": 0.527,
    "detailed": 0.943
  },
  "matched_events": 5,
  "candidate_events": 5,
  "reference_events": 5,
  "metrics": {
    "global_caption_f1": 0.668,
    "event_boundary_iou": 0.902,
    "event_caption_f1": 0.930,
    "temporal_coverage": 1.0,
    "temporal_coverage_delta": 0.100,
    "consistency": 1.0,
    "hallucination": 0.242
  }
}
```
