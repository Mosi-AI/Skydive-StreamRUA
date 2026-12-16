# Native RoboDojo assets for General Pickup

[The installer](../../tools/setup_isaac_assets.py) prepares one native
`general_pickup` scene for `arx_x5`, layout set 0, layout 3. It needs Python
3.10+ on Linux and a filesystem supporting hard links. It uses the standard
library, installs no dependencies, accepts no licenses and starts no GPU
process. Use the public sources under their applicable terms. Only the
[SHA-256 manifest](../../tools/isaac_assets.sha256) and code travel with the
project. Keep downloaded files and local planner configurations out of Git.

## Install and verify

Run from the source root with a dedicated prefix whose parent already
exists. The prefix is the **parent** of `Assets` and `external`. The first
command downloads missing files. The second is read-only and offline.

```bash
ASSET_ROOT="$HOME/robodojo-assets"
python3 -I -B -S tools/setup_isaac_assets.py --root "$ASSET_ROOT" --with-external
python3 -I -B -S tools/setup_isaac_assets.py --root "$ASSET_ROOT" --with-external --verify-only
```

Omit `--with-external` from both commands for the dataset alone. Add it
later to fetch only missing camera-stand materials. A successful command
exits 0 and prints one JSON report. `existing`, `copied`, `downloaded` and
`verified_bytes` count the pinned files. The separately generated
`Assets/Robots/x5/curobo.yml` has its own status and path-dependent digest.

| Selection | Pinned files | Verified bytes | Files including cuRobo |
| --- | ---: | ---: | ---: |
| Dataset | 102 | 482,973,187 | 103 |
| Dataset and external materials | 111 | 498,865,679 | 112 |

## Use the assets in the simulator

RoboDojo expects `Assets` at its checkout root. A new checkout without an
existing asset link can itself be the install prefix. With separate storage,
make the installed `Assets` directory visible at the checkout's `Assets`
mount or existing link. Pass the actual storage prefix to the installer.
It creates no checkout links and refuses to follow links inside the prefix.

For offline materials add `--material-cache "$ASSET_ROOT/external"` to the
[native server](../../tools/bench_isaac_server.py) command. The server
expects this directory to contain
`omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/`.
It redirects the camera stand's three MDL references in memory. The six
active PNGs retain their relative paths. The installer leaves the USD
unchanged. One additional stand normal map referenced by the source USD
is unpublished and has no fabricated replacement.

The installer expands the [X5 planner template](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/Assets/Robots/x5/curobo_tmp.yml)
using the absolute spelling of the selected prefix. The two paths must
resolve inside the simulator. For a different container mount, pass
`--runtime-root "$SIM_ASSET_PREFIX"` on both install and verification.
Set that variable to the absolute prefix visible inside the container,
one level above `Assets`. The tool writes only under `--root`.

## Reuse, relocation and failures

To relocate a verified installation, set `SOURCE_ROOT` to its prefix and
`ASSET_ROOT` to a fresh destination. This copies independent files, checks
their hashes and generates a new planner configuration. The old configuration
is never copied.

```bash
python3 -I -B -S tools/setup_isaac_assets.py --root "$ASSET_ROOT" \
  --reuse "$SOURCE_ROOT" --offline --with-external
```

- `--offline` prohibits network access. Without it, `--reuse` can supply a
  partial cache and missing entries come from the public sources. A bad
  local digest stops installation. Already verified destination files stay
  untouched. With all original files present, `--offline` alone can generate
  a missing local configuration.
- A nonzero exit signals a problem. On a mismatch the diagnostic includes
  the relative file name and expected and observed SHA-256. Existing files
  stay intact. New transfers use a private sibling `.NAME.part-*` file.
  A failed or interrupted transfer stays there for inspection. A successful
  transfer gets its final name only after its staged bytes verify, without
  replacing a concurrent writer's file. Reruns skip verified files and
  restart missing transfers. Use a fresh prefix for a conflicting installation.
- For an independent check of all 111 files, run the following from the
  source root. The installer's `--verify-only` additionally checks cuRobo.

```bash
manifest="$PWD/tools/isaac_assets.sha256"
(cd "$ASSET_ROOT" && sha256sum --check --quiet "$manifest")
```

## Scope and tests

The [dataset revision](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets)
supplies one version file, four layout files, 25 object files, 15 robot
files, 15 room files, 41 material files and one HDR. Its 102 SHA-256
digests match the published LFS objects. The optional nine digests pin
the bytes served by the NVIDIA material URLs. The [seed manager](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/env/seed_manager/seed_manager.py)
numbers matching layouts in numeric order. Files 0 through 2 preserve
the index for `reset(seed=[3])`. Only layout 3 has its full scene here.
Other layouts and server warm-up tasks need additional assets.

Run the offline [unit tests](../../tests/test_bench_isaac_assets.py) with
synthetic payloads and HTTP responses. The [native frame test](native-frame.md)
separately checks the simulator and cameras.

```bash
python3 -B -S -m unittest discover -s tests -p 'test_bench_isaac_assets.py' -v
```
