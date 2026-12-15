# Four schedules on the same machine

[Methods](../MEASUREMENTS.md) · [中文](schedules.zh-CN.md)

**Interim results · 82 / 160 trials recorded.** Each row includes all available observations for that mode. Wait for the full rotation before comparing modes or assessing acceptance.

Each numeric triple gives **p50 / p95 / maximum** by nearest rank. Times are in milliseconds unless labelled. Timing windows pool the measured step gaps. Other percentiles use one value per episode. See [all rows](trials.csv), [step clocks](intervals.json.gz) and [statistics with sample sizes](results.json).

## D10 · One change

| Mode | Pass | Native true | Untriggered | Matched at v2 | Matched at last | Stalls | Version errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 10/10 | 10 | 0 | 10 | 10 | 0 | 0 |
| event-1 | 10/10 | 10 | 0 | 10 | 10 | 0 | 0 |
| stream-1 | 11/11 | 11 | 0 | 10 | 10 | 0 | 0 |
| stream-4 | 10/10 | 10 | 0 | 10 | 10 | 0 | 0 |

| Mode | Physical turn | Ready → commit | Input → commit | Input → ready |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 623.0 / 674.7 / 674.7 | 7.9 / 9.9 / 9.9 | 441.4 / 496.5 / 496.5 | 435.3 / 488.3 / 488.3 |
| event-1 | 695.7 / 703.1 / 703.1 | 37.9 / 53.8 / 53.8 | 515.3 / 520.9 / 520.9 | 468.3 / 495.8 / 495.8 |
| stream-1 | 689.0 / 769.1 / 769.1 | 45.2 / 56.0 / 56.0 | 510.9 / 587.9 / 587.9 | 462.9 / 580.2 / 580.2 |
| stream-4 | 689.5 / 703.4 / 703.4 | 23.2 / 50.4 / 50.4 | 507.8 / 518.2 / 518.2 | 463.5 / 505.3 / 505.3 |

| Mode | Window n | Window gap | All gaps n | Full gap |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 90 | 50.0 / 483.3 / 528.1 | 2680 | 50.0 / 50.5 / 600.0 |
| event-1 | 187 | 50.0 / 50.9 / 52.4 | 2824 | 50.0 / 50.4 / 74.8 |
| stream-1 | 209 | 50.0 / 51.2 / 74.2 | 3111 | 50.0 / 50.6 / 84.8 |
| stream-4 | 186 | 50.0 / 50.8 / 58.3 | 2822 | 50.0 / 50.6 / 80.4 |

| Mode | Queue | Frame ready | Vision | First XYZ | Full program |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 0.1 / 0.7 / 0.7 | 89.5 / 102.6 / 102.6 | 101.6 / 115.1 / 115.1 | 221.6 / 237.9 / 237.9 | 1174.4 / 1190.3 / 1190.3 |
| event-1 | 0.3 / 0.7 / 0.7 | 83.3 / 92.0 / 92.0 | 102.9 / 114.6 / 114.6 | 233.7 / 239.9 / 239.9 | 1206.3 / 1216.5 / 1216.5 |
| stream-1 | 0.6 / 8.9 / 8.9 | 88.0 / 117.4 / 117.4 | 103.7 / 117.5 / 117.5 | 232.1 / 241.4 / 241.4 | 1212.9 / 1231.9 / 1231.9 |
| stream-4 | 0.5 / 4.2 / 4.2 | 85.5 / 99.8 / 99.8 | 108.6 / 115.6 / 115.6 | 226.4 / 248.1 / 248.1 | 1196.9 / 1208.9 / 1208.9 |

| Mode | Control Hz | Camera Hz | Inference Hz | Review Hz | Frames reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 19.36 / 19.39 / 19.39 | 19.38 / 19.42 / 19.42 | 0.07 / 0.07 / 0.07 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| event-1 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.03 | 0.07 / 0.07 / 0.07 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| stream-1 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.03 | 2.19 / 2.24 / 2.24 | 2.12 / 2.17 / 2.17 | 30 / 31 / 31 |
| stream-4 | 20.00 / 20.00 / 20.00 | 20.02 / 20.03 / 20.03 | 3.81 / 3.83 / 3.83 | 3.67 / 3.69 / 3.69 | 52 / 52 / 52 |

## D08 · Revise a pending change

| Mode | Pass | Native true | Untriggered | Matched at v2 | Matched at last | Stalls | Version errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 10/10 | 0 | 0 | 10 | 0 | 0 | 0 |
| event-1 | 10/10 | 0 | 0 | 10 | 0 | 0 | 0 |
| stream-1 | 10/11 | 0 | 0 | 10 | 0 | 0 | 0 |
| stream-4 | 10/10 | 0 | 0 | 10 | 0 | 0 | 0 |

| Mode | v2/v3 overlap | Ready → commit | Input → commit | Input → ready |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 0.0 / 0.0 / 0.0 | 7.9 / 8.7 / 8.7 | 697.1 / 709.9 / 709.9 | 689.0 / 701.4 / 701.4 |
| event-1 | 0.0 / 0.0 / 0.0 | 24.6 / 56.8 / 56.8 | 712.9 / 759.9 / 759.9 | 698.5 / 718.8 / 718.8 |
| stream-1 | 0.0 / 0.0 / 0.0 | 30.5 / 51.5 / 51.5 | 712.4 / 758.6 / 758.6 | 691.1 / 707.1 / 707.1 |
| stream-4 | 189.4 / 219.6 / 219.6 | 36.9 / 85.1 / 85.1 | 506.4 / 614.1 / 614.1 | 454.4 / 606.4 / 606.4 |

| Mode | Window n | Window gap | All gaps n | Full gap |
| --- | ---: | ---: | ---: | ---: |
| serial-1 | 60 | 50.2 / 889.3 / 908.9 | 2420 | 50.0 / 50.5 / 908.9 |
| event-1 | 240 | 50.0 / 50.5 / 51.9 | 2420 | 50.0 / 50.4 / 72.7 |
| stream-1 | 264 | 50.0 / 50.4 / 57.0 | 2662 | 50.0 / 50.5 / 125.8 |
| stream-4 | 196 | 50.0 / 51.1 / 56.9 | 2420 | 50.0 / 50.8 / 102.0 |

| Mode | Queue | Frame ready | Vision | First XYZ | Full program |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 344.8 / 350.0 / 350.0 | -65.9 / -42.1 / -42.1 | 101.5 / 102.5 / 102.5 | 218.4 / 224.5 / 224.5 | 1143.6 / 1150.6 / 1150.6 |
| event-1 | 347.9 / 361.6 / 361.6 | 81.4 / 98.2 / 98.2 | 101.5 / 103.0 / 103.0 | 218.7 / 223.0 / 223.0 | 1149.0 / 1182.1 / 1182.1 |
| stream-1 | 347.0 / 356.3 / 356.3 | 83.4 / 97.4 / 97.4 | 101.7 / 104.0 / 104.0 | 212.7 / 220.7 / 220.7 | 1150.9 / 1216.9 / 1216.9 |
| stream-4 | 0.8 / 11.6 / 11.6 | 84.3 / 102.2 / 102.2 | 104.3 / 217.8 / 217.8 | 220.9 / 248.5 / 248.5 | 1151.0 / 1266.2 / 1266.2 |

| Mode | Control Hz | Camera Hz | Inference Hz | Review Hz | Frames reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 18.70 / 18.76 / 18.76 | 18.73 / 18.78 / 18.78 | 0.15 / 0.15 / 0.15 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| event-1 | 20.00 / 20.00 / 20.00 | 20.02 / 20.04 / 20.04 | 0.16 / 0.16 / 0.16 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 |
| stream-1 | 20.00 / 20.00 / 20.00 | 20.03 / 20.04 / 20.04 | 2.06 / 2.14 / 2.14 | 1.90 / 1.98 / 1.98 | 23 / 24 / 24 |
| stream-4 | 20.00 / 20.00 / 20.00 | 20.02 / 20.04 / 20.04 | 3.71 / 3.79 / 3.79 | 3.46 / 3.55 / 3.55 | 42 / 43 / 43 |

v3 returns to the original goal, so there is no physical turn. The overlap interval is the intersection from the start of each visual forward through the first complete waypoint returned. The v3 camera state can differ with scheduling. Use this as a burst workload, not an identical-image speed test.

## Startup costs on D10

Cold n counts new worker pools. The single-card modes sometimes inherit the same pool. Ready includes allocation, validation and simulation warmup. Load and forward times are for the fixed reference card. Peak memory is in MiB per device as tracked by PyTorch.

| Mode | Cold n | Ready | Load | First vision | Warm vision | Max MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-1 | 8 | 20664.3 / 29485.4 / 29485.4 | 15074.0 / 17748.6 / 17748.6 | 1635.5 / 1750.7 / 1750.7 | 115.0 / 123.8 / 123.8 | 10488.7 |
| event-1 | 3 | 21551.3 / 23159.8 / 23159.8 | 16036.1 / 17737.2 / 17737.2 | 1556.1 / 1766.4 / 1766.4 | 115.1 / 119.2 / 119.2 | 10488.7 |
| stream-1 | 0 | — / — / — | — / — / — | — / — / — | — / — / — | 10488.7 |
| stream-4 | 10 | 20044.0 / 22143.6 / 22143.6 | 14467.1 / 16414.4 / 16414.4 | 1474.7 / 1886.2 / 1886.2 | 111.3 / 118.0 / 118.0 | 10488.7 |

## Failures retained

- `02-D08-stream-1` · `concurrent_request`

Rebuild with `python3 tools/tables.py`. The same command with `--check` verifies the documents without writing files.
