# Four schedules on the same machine

[Methods](../MEASUREMENTS.md) · [中文](schedules.zh-CN.md)

Four RTX 4090s on one host. Each mode ran 20 D10 trials and 20 D08 trials. The table shows D10 in milliseconds and includes failures.

Each numeric triple gives **p50 / p95 / maximum** by nearest rank. Times are in milliseconds unless labelled. Timing windows pool the measured step gaps. Other percentiles use one value per episode. See [all rows](trials.csv), [step clocks](intervals.json.gz) and [statistics with sample sizes](results.json).

## D10 · One change

| Mode | Pass | Native true | Untriggered | Matched at v2 | Matched at last | Stalls | Version errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 20/20 | 20 | 0 | 20 | 20 | 0 | 0 |
| event-1 | 20/20 | 20 | 0 | 20 | 20 | 0 | 0 |
| stream-1 | 20/20 | 20 | 0 | 20 | 20 | 0 | 0 |
| stream-4 | 20/20 | 20 | 0 | 20 | 20 | 0 | 0 |

| Mode | Physical turn | Ready → commit | Input → commit | Input → ready |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 623.0 / 674.7 / 697.8 | 7.8 / 9.1 / 9.9 | 441.4 / 483.1 / 496.5 | 433.5 / 473.2 / 488.3 |
| event-1 | 654.7 / 702.2 / 703.1 | 26.0 / 48.0 / 53.8 | 481.4 / 520.2 / 520.9 | 456.9 / 495.8 / 503.2 |
| stream-1 | 688.4 / 735.9 / 769.1 | 31.8 / 54.8 / 56.0 | 510.2 / 558.9 / 587.9 | 461.7 / 520.3 / 580.2 |
| stream-4 | 652.6 / 700.3 / 703.4 | 23.5 / 33.8 / 50.4 | 468.8 / 515.8 / 518.2 | 446.3 / 490.9 / 505.3 |

| Mode | Window n | Window gap | All gaps n | Full gap |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 180 | 50.0 / 478.7 / 528.1 | 5360 | 50.0 / 50.4 / 600.0 |
| event-1 | 370 | 50.0 / 50.8 / 52.4 | 5640 | 50.0 / 50.4 / 74.8 |
| stream-1 | 376 | 50.0 / 51.0 / 74.2 | 5649 | 50.0 / 50.5 / 84.8 |
| stream-4 | 367 | 50.0 / 50.8 / 58.3 | 5634 | 50.0 / 50.5 / 80.4 |

| Mode | Queue | Frame ready | Vision | First XYZ | Full program |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 0.3 / 0.9 / 1.3 | 84.6 / 94.8 / 102.6 | 102.1 / 107.9 / 115.1 | 221.1 / 236.1 / 237.9 | 1171.2 / 1187.9 / 1190.3 |
| event-1 | 0.5 / 1.2 / 1.3 | 84.0 / 97.3 / 110.8 | 102.5 / 107.8 / 114.6 | 221.9 / 239.9 / 260.0 | 1184.6 / 1216.5 / 1221.7 |
| stream-1 | 0.7 / 5.2 / 8.9 | 86.1 / 102.5 / 117.4 | 103.5 / 117.4 / 117.5 | 228.4 / 239.5 / 241.4 | 1193.5 / 1230.7 / 1231.9 |
| stream-4 | 0.6 / 3.4 / 4.2 | 86.1 / 99.8 / 117.5 | 101.2 / 113.0 / 115.6 | 222.0 / 241.0 / 248.1 | 1180.0 / 1207.4 / 1208.9 |

| Mode | Control Hz | Camera Hz | Inference Hz | Review Hz | Frames reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 19.36 / 19.40 / 19.42 | 19.39 / 19.43 / 19.44 | 0.07 / 0.07 / 0.07 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| event-1 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.04 | 0.07 / 0.07 / 0.07 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| stream-1 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.03 | 2.19 / 2.20 / 2.24 | 2.12 / 2.13 / 2.17 | 30 / 30 / 31 |
| stream-4 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.03 | 3.83 / 3.83 / 3.84 | 3.69 / 3.69 / 3.69 | 52 / 52 / 52 |

## D08 · Revise a pending change

| Mode | Pass | Native true | Untriggered | Matched at v2 | Matched at last | Stalls | Version errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 20/20 | 0 | 0 | 20 | 0 | 0 | 0 |
| event-1 | 20/20 | 0 | 0 | 20 | 0 | 0 | 0 |
| stream-1 | 19/20 | 0 | 0 | 20 | 0 | 0 | 0 |
| stream-4 | 20/20 | 0 | 0 | 20 | 0 | 0 | 0 |

| Mode | v2/v3 overlap | Ready → commit | Input → commit | Input → ready |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 0.0 / 0.0 / 0.0 | 7.6 / 8.5 / 8.7 | 670.0 / 709.9 / 716.5 | 662.6 / 701.4 / 708.8 |
| event-1 | 0.0 / 0.0 / 0.0 | 26.2 / 49.7 / 56.8 | 701.4 / 755.3 / 759.9 | 676.2 / 718.8 / 727.8 |
| stream-1 | 0.0 / 0.0 / 0.0 | 30.5 / 51.5 / 52.8 | 675.4 / 758.6 / 761.6 | 645.6 / 707.1 / 708.8 |
| stream-4 | 189.4 / 216.3 / 219.6 | 30.9 / 53.4 / 85.1 | 464.5 / 555.1 / 614.1 | 438.9 / 491.2 / 606.4 |

| Mode | Window n | Window gap | All gaps n | Full gap |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 120 | 50.2 / 880.3 / 912.1 | 4840 | 50.0 / 50.4 / 912.1 |
| event-1 | 471 | 50.0 / 50.4 / 51.9 | 4840 | 50.0 / 50.4 / 78.4 |
| stream-1 | 474 | 50.0 / 50.3 / 57.0 | 4840 | 50.0 / 50.4 / 125.8 |
| stream-4 | 377 | 50.0 / 50.8 / 56.9 | 4840 | 50.0 / 50.6 / 102.0 |

| Mode | Queue | Frame ready | Vision | First XYZ | Full program |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 332.6 / 346.6 / 350.0 | -65.9 / -46.7 / -42.1 | 100.4 / 101.9 / 102.5 | 207.5 / 224.5 / 253.7 | 1132.1 / 1150.6 / 1187.2 |
| event-1 | 343.3 / 361.6 / 395.5 | 80.3 / 98.2 / 99.5 | 100.6 / 102.6 / 103.0 | 209.1 / 222.1 / 223.0 | 1145.0 / 1176.4 / 1182.1 |
| stream-1 | 310.0 / 354.7 / 356.3 | 84.2 / 100.5 / 120.4 | 100.9 / 103.9 / 104.0 | 207.8 / 220.7 / 222.6 | 1147.5 / 1180.5 / 1216.9 |
| stream-4 | 0.9 / 11.6 / 34.3 | 83.4 / 103.6 / 106.3 | 103.9 / 114.6 / 217.8 | 207.7 / 236.9 / 248.5 | 1145.9 / 1189.0 / 1266.2 |

| Mode | Control Hz | Camera Hz | Inference Hz | Review Hz | Frames reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 18.74 / 18.76 / 18.77 | 18.77 / 18.80 / 18.80 | 0.15 / 0.15 / 0.15 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| event-1 | 20.00 / 20.00 / 20.00 | 20.03 / 20.03 / 20.04 | 0.16 / 0.16 / 0.16 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| stream-1 | 20.00 / 20.00 / 20.00 | 20.03 / 20.03 / 20.04 | 2.06 / 2.14 / 2.14 | 1.90 / 1.98 / 1.98 | 23 / 24 / 24 |
| stream-4 | 20.00 / 20.00 / 20.00 | 20.02 / 20.04 / 20.05 | 3.79 / 3.79 / 3.80 | 3.54 / 3.55 / 3.55 | 43 / 43 / 43 |

v3 returns to the original goal, so there is no physical turn. The overlap interval is the intersection from the start of each visual forward through the first complete waypoint returned. The v3 camera state can differ with scheduling. Use this as a burst workload, not an identical-image speed test.

## Startup costs on D10

Cold n counts new worker pools. The single-card modes sometimes inherit the same pool. Ready includes allocation, validation and simulation warmup. Load and forward times are for the fixed reference card. Peak memory is in MiB per device as tracked by PyTorch.

| Mode | Cold n | Ready | Load | First vision | Warm vision | Max MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 16 | 19652.4 / 29485.4 / 29485.4 | 14474.0 / 17748.6 / 17748.6 | 1432.8 / 1750.7 / 1750.7 | 115.0 / 123.8 / 123.8 | 10488.7 |
| event-1 | 5 | 19495.5 / 23159.8 / 23159.8 | 14732.7 / 17737.2 / 17737.2 | 1528.6 / 1766.4 / 1766.4 | 115.0 / 119.2 / 119.2 | 10488.7 |
| stream-1 | 0 | — / — / — | — / — / — | — / — / — | — / — / — | 10488.7 |
| stream-4 | 20 | 19570.3 / 20599.7 / 22143.6 | 14373.2 / 15038.0 / 16414.4 | 1453.1 / 1789.3 / 1886.2 | 111.6 / 117.7 / 118.0 | 10488.7 |

## Within-trial differences on D10

B minus A on matched inputs, per trial. Positive values mean B took longer or saw a larger gap. These are paired differences, so the p95 column can differ from subtracting two p95 values.

| A | B | n | Turn | Queue | Response | Max gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | event-1 | 20 | 35.1 / 91.7 / 100.7 | 0.2 / 0.6 / 0.8 | 14.2 / 66.3 / 83.8 | -427.9 / -412.7 / -407.7 |
| event-1 | stream-1 | 20 | -7.2 / 82.4 / 86.9 | 0.2 / 4.5 / 8.8 | 5.6 / 78.5 / 105.4 | 0.0 / 5.8 / 23.1 |
| stream-1 | stream-4 | 20 | -13.4 / 47.7 / 59.3 | -0.4 / 1.5 / 3.0 | -10.6 / 30.4 / 44.0 | -0.1 / 5.0 / 7.1 |

## Failures retained

- `02-D08-stream-1` · `concurrent_request`

Rebuild with `python3 tools/tables.py`. The same command with `--check` verifies the documents without writing files.
