# Standalone attempts

Each row in [attempts.csv](attempts.csv) represents one real Fast-RUA-4B-SFT episode, including development failures. All used four prewarmed replicas. The software changed between attempts. These counts describe development history. Matched comparisons and long tasks are tracked separately.

| Case | Started | Passed | Failed after trigger | Untriggered | Incomplete capture |
| --- | ---: | ---: | ---: | ---: | ---: |
| D01 | 3 | 3 | 0 | 0 | 0 |
| D02 | 2 | 2 | 0 | 0 | 0 |
| D03 | 2 | 2 | 0 | 0 | 0 |
| D04 | 3 | 3 | 0 | 0 | 0 |
| D05 | 3 | 2 | 1 | 0 | 0 |
| D06 | 2 | 2 | 0 | 0 | 0 |
| D07 | 2 | 2 | 0 | 0 | 0 |
| D08 | 2 | 2 | 0 | 0 | 0 |
| D09 | 2 | 2 | 0 | 0 | 0 |
| D01-late | 2 | 2 | 0 | 0 | 0 |
| straight | 1 | 1 | 0 | 0 | 0 |
| cut | 1 | 1 | 0 | 0 | 0 |
| live-text | 6 | 2 | 3 | 1 | 0 |
| live-voice | 1 | 0 | 0 | 0 | 1 |

A missed trigger counts against success. The outcome columns are disjoint. A server pass checks only the commands actually received in live mode. Native success only tests for milk in the basket. In the failed D05, native success was true while both fingers still held the carton. Visual checks blocked release.

## Browser checks

[Browser attempts](browser-attempts.csv) expands the same seven live rows. The text window starts at the correction step and ends five steps after the physical turn. It requires ordered frames, all callbacks, no page errors or faults and load, draw and presentation intervals of at most 100 ms. Three windows passed, two failed and one never triggered. The table also requires the browser test to finish. One passing window had a later screenshot timeout.

The virtual microphone delivered one final transcript and milk reached the basket. A word was misrecognized and capture ended early. Physical microphone use remains untested. The two scripted D07 episodes used a selected synthetic fixture.

## Reading the records

Steps start at reset 0. The first active step is 13. Vertical bars separate successive events. Blank cells indicate unavailable or inapplicable measurements. Turn times use server receipt through the physical step ending with more than 1 mm progress toward the new target and increasing distance from the old target. Browser delays use client timestamps only. Full control gaps cover all motion steps from 13 onward. Injected D09 waits stay in those rows.

Each simulation replay checked every recorded step and recomputed active controls. The rerendered frame count reports how many camera images were checked against a new render. Raw logs remain local. SHA-256 values identify event and step files and the compact source manifest. The selected rows correspond to bundled control traces.

The [summary](attempts.json) separates the M0 wrist-lift baseline, controller calibrations, simulated decoder tests and audio fixture selection. To reproduce a selected trajectory on the CPU, run `./run.sh replay D05 --all-frames` after simulation setup. Replace D05 with a selected case label to inspect another recording.
