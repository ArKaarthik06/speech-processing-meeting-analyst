# Legacy prototype (superseded)

The first version of the project (voice-enrollment demo with two speakers). Kept for
reference only - it is not used by MinutesAI. Known issues that motivated the rewrite:

- MFCC voiceprint: the std half of the vector was constant and the mean half was dominated
  by loudness, so all speakers scored ~0.999 cosine similarity.
- Evaluated only on a 17 s synthetic "meeting" with digital silence; DER rose from 0.3% to
  54-60% with mild noise and a third speaker.
- Similarity threshold (0.25) accepted any voice as an enrolled person; un-enrolled speakers
  were merged into one "Unknown"; clustering mode collapsed to one speaker.
- DER compared label names directly (no optimal speaker mapping).
- No due dates, no tracking, no search, no persistence of meetings.
