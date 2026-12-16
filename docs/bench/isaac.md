# Native RoboDojo environment and offline checks

Start here for the single-scene RoboDojo `general_pickup/arx_x5` run. For an
existing image, go to [GPU isolation](#isolate-one-allocated-gpu) and the
[offline check](#run-the-offline-check). See [scene assets](isaac_assets.md)
for downloads and [native operation](native.md) for the server and rollout.
The [CPU port](robodojo.md) uses its own Python environment.

**Permission comes first.** The operator must review the
[NVIDIA Omniverse terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html)
and applicable software and asset licenses and have authorization before
downloading, installing or running them. Stop if authorization is missing.
[NVIDIA's Python instructions](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
describe an interactive prompt on first import. Handle it in person in the
isolated runtime before unattended use. No command here supplies an answer.
NVIDIA marks 5.1 as unsupported. We pin it for reproducibility.

## Stage the source and Python environment

The reference environment used Ubuntu 22.04 x86-64, glibc 2.35, CPython
3.11.18, Isaac Sim 5.1.0.0 including all three extension caches, Isaac Lab
2.3.2 and [PyTorch 2.7.0 for CUDA 12.8](https://pytorch.org/get-started/previous-versions/).
These instructions reconstruct the packages and source paths inspected in
the native camera and physics smoke test. An offline pip dry run against
installed metadata reproduced 162 base packages plus pip and 36 separately
staged packages. The vendor indexes listed CPython 3.11 Linux x86-64 wheels
for all 25 Isaac Sim packages and the three CUDA builds of PyTorch, torchvision
and torchaudio. A fresh installation from public indexes has not been tested
end to end.

Use a clean user-owned staging environment with network access, no attached
GPUs, Git, Bash, binutils, CA certificates, a C/C++ build toolchain, Python
3.11 with venv and headers, and a UTF-8 locale. Leave enough local space for
the wheels, their extracted contents, assets and shader caches. Provision
the runtime libraries in the image as described [below](#provision-the-graphics-libraries).
Keep all absolute paths free of whitespace, colons and shell substitutions.
Run the blocks in order from the StreamRUA directory containing `tools/`.
Record `SIM_ROOT` for use inside the isolated runtime.

```bash
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
SIM_ROOT=$(mktemp -d "$HOME/robodojo.XXXXXXXX")
printf 'SIM_ROOT=%s\n' "$SIM_ROOT"
```

### Define the paths

Use this path block again after entering the runtime with the same absolute
`SIM_ROOT` and source tree mounted. Keep the venv's base Python available at
the original path too.

```bash
: "${SIM_ROOT:?set the absolute staging root}"
export ROBODOJO_ROOT="$SIM_ROOT/RoboDojo" ASSET_ROOT="$SIM_ROOT/assets"
export PY="$SIM_ROOT/venv/bin/python" SITE="$SIM_ROOT/venv/lib/python3.11/site-packages"
export ISAACSIM="$SITE/isaacsim" EXTRAS="$SIM_ROOT/extras"
export KIT_COPY="$SIM_ROOT/experiences/isaaclab.python.kit"
export KIT_ROOT="$SIM_ROOT/runtime/kit" MATERIAL_CACHE="$ASSET_ROOT/external"
export LAB_SOURCE="$ROBODOJO_ROOT/third_party/IsaacLab/source"
```

### Check out the pinned sources

Use the [RoboDojo commit](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e)
and its recorded submodules. Updating from the upstream branches can change
both the experience and the evaluation code.

```bash
git clone --no-checkout https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_ROOT"
git -C "$ROBODOJO_ROOT" checkout --detach 1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e
git -C "$ROBODOJO_ROOT" submodule update --init --checkout -- \
  third_party/IsaacLab third_party/curobo XPolicyLab
test "$(git -C "$ROBODOJO_ROOT/third_party/IsaacLab" rev-parse HEAD)" = afca7b09d60d8beb9c1cb28b43066499940b969b
test "$(git -C "$ROBODOJO_ROOT/third_party/curobo" rev-parse HEAD)" = d17b54ce32cba095c0b000c4c58777075d11de0e
test "$(git -C "$ROBODOJO_ROOT/XPolicyLab" rev-parse HEAD)" = e17e8b0934d193374a1aa16d90c9f0c64ca46d2e
```

### Install the Python packages

Install the base in a new venv. The local CUDA build suffix selects the
matching PyTorch wheels. Isaac Sim pins many other transitive versions.
Use only approved indexes or a verified private wheel cache.

```bash
python3.11 -m venv "$SIM_ROOT/venv"
"$PY" -m pip install --upgrade pip==26.3.1
BASE=(
  'isaacsim[all,extscache]==5.1.0.0'
  torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128
  numpy==1.26.0 scipy==1.15.3 pillow==11.3.0 packaging==23.0 typing-extensions==4.12.2
  filelock==3.13.1 websockets==12.0 opencv-python-headless==4.11.0.86 trimesh==4.5.1
  annotated-types==0.8.0 anyio==4.14.2 certifi==2026.11.20 cffi==2.1.1
  cloudpickle==3.1.3 einops==0.8.2 farama-notifications==0.0.6 flatdict==4.0.0
  gymnasium==1.2.1 h11==0.16.0 hidapi==0.14.0.post2 imageio-ffmpeg==0.8.2
  joblib==1.6.0 msgpack==1.2.4 msgpack-numpy==0.4.8 narwhals==2.31.0 omegaconf==2.4.0
  prettytable==3.3.0 pycparser==3.12 pydantic==2.11.10 pyglet==1.5.31 pyjwt==2.15.1
  pypng==0.20220715.0 scikit-learn==1.9.1 setuptools==79.0.1 setuptools-scm==10.2.1
  starlette==0.45.3 threadpoolctl==3.8.0 transforms3d==0.4.2 typing-inspection==0.4.2
  urllib3==2.8.1 vcs-versioning==2.2.2 warp-lang==1.11.0 wcwidth==0.9.6 wheel==0.45.1
)
"$PY" -m pip install --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128 "${BASE[@]}"
"$PY" -m pip check
```

The tested scene also uses a separate directory prepended to `PYTHONPATH`.
Reproduce its 36 packages in a fresh directory with no dependency expansion.
Keep this overlay separate so it can be removed from the import path without
changing the base installation.

```bash
EXTRA=(
  colorlog==6.12.0 contourpy==1.3.3 cuda-bindings==12.9.11 cuda-core==1.3.1
  cuda-pathfinder==1.10.0 cycler==0.12.1 einops==0.8.2 fonttools==4.69.1
  h5py==3.16.0 imageio==2.38.2 importlib-resources==7.1.0 kiwisolver==1.5.1
  lxml==6.2.1 markdown-it-py==4.3.0 matplotlib==3.10.3 mdurl==0.1.2 nodeenv==1.12.0
  numpy-quaternion==2024.0.13 onnx==1.18.0 protobuf==5.29.5 pycollada==0.9.3
  pygments==2.21.0 pyliblzfse==0.4.1 pyparsing==3.3.4 pyzmq==27.3.0 rich==15.0.0
  rtree==1.4.1 safetensors==0.8.0 shapely==2.2.0 svg-path==7.1 tomli==2.5.0
  tqdm==4.70.2 typing-inspect==0.9.0 tyro==1.0.17 viser==1.1.1 yourdfpy==0.0.60
)
mkdir "$EXTRAS"
"$PY" -m pip install --no-deps --target "$EXTRAS" "${EXTRA[@]}"
```

**Scope of this environment.** The `pip check` above covers only the base.
The overlay changes the effective versions of contourpy, cycler, fonttools,
imageio, kiwisolver, pyparsing and rtree. The combined metadata also leaves
requirements of typing-inspect, tyro and viser unsatisfied. Missing packages
include mypy-extensions, docstring-parser, typeguard, msgspec and zstandard.
The installed typing-extensions, rich and websockets versions conflict with
those tools. Treat the overlay as specific to this simulation path. Training,
the full cuRobo build and optional viewers need their own validation.

## Prepare assets and a separate experience

Follow the [asset instructions](isaac_assets.md) for the
[installer](../../tools/setup_isaac_assets.py) and its
[SHA-256 manifest](../../tools/isaac_assets.sha256). Include the external
materials for offline operation. The asset root contains both `Assets/`
and `external/`. In a fresh checkout, link the former into RoboDojo once.
If the target already exists, check it before proceeding.

```bash
"$PY" -I -B -S tools/setup_isaac_assets.py --root "$ASSET_ROOT" --with-external
"$PY" -I -B -S tools/setup_isaac_assets.py --root "$ASSET_ROOT" --with-external --verify-only
ln -sT "$ASSET_ROOT/Assets" "$ROBODOJO_ROOT/Assets"
```

The [pinned Isaac Lab experience](https://github.com/yuechen0614/IsaacLab/blob/afca7b09d60d8beb9c1cb28b43066499940b969b/apps/isaaclab.python.kit)
requests URDF importer **2.4.31 exact**. The inspected Isaac Sim 5.1.0.0
wheel provides **2.4.30**. This is an explicit compatibility change in the
generated copy. It keeps `exact = true`. The smoke test exercised this scene
with 2.4.30 and establishes no general equivalence between importer versions.

[prepare_isaac_experience.py](../../tools/prepare_isaac_experience.py)
checks the original template SHA-256 and the installed importer's
`config/extension.toml`. It retains 2.4.31 when available and rejects any
other version. It also changes `"${app}/../source"` to the absolute Isaac Lab
source path because moving the experience changes `${app}`. The output must
be a new file outside the checkouts and installation. The second command
checks the entire generated file without writing.

```bash
PREPARE=(tools/prepare_isaac_experience.py --repo-root "$ROBODOJO_ROOT"
         --isaacsim "$ISAACSIM" --output "$KIT_COPY")
"$PY" -I -B -S "${PREPARE[@]}"
"$PY" -I -B -S "${PREPARE[@]}" --check
```

If the container remaps the checkout, add `--runtime-source` with the absolute
in-container `third_party/IsaacLab/source` directory to both calls. For
remapped assets, supply the corresponding in-container prefix to the asset
tool's `--runtime-root` when preparing and checking the planner configuration.
Ensure the `Assets` link also resolves inside the child. Keep the same paths
across staging and runtime when possible.

## Provision the graphics libraries

Use an Ubuntu 22.04 runtime image with binutils, a working UTF-8 locale and
the libraries below. A desktop session is unnecessary. A minimal headless
image can still need X11 clients and GLU. For a user-owned staging directory
on Ubuntu 22.04 with current signed apt indexes, the following downloads
and unpacks neutral libraries without running package installers. Skip it if
the image already provides them. `apt-get download` fetches only the named
packages. The image still needs their transitive OS dependencies.

```bash
(
  mkdir "$SIM_ROOT/debs" "$SIM_ROOT/neutral"
  cd "$SIM_ROOT/debs"
  apt-get download libvulkan1 libglvnd0 libgl1 libglx0 libegl1 libopengl0 libglu1-mesa \
    libxt6 libice6 libsm6 libx11-6 libx11-xcb1 libxcb1 libxext6 libxfixes3 libxi6 \
    libxrender1 libxrandr2 libxcursor1 libxinerama1 libxkbcommon0 libxkbcommon-x11-0 \
    libxmu6 libxtst6 libxcb-render0 libxcb-xkb1 libxcomposite1 libxdamage1 libxss1 \
    libxkbfile1 libxv1 libwayland-client0 libasound2 libunwind8 libdbus-1-3 \
    libfontconfig1 libglib2.0-0
  for deb in ./*.deb; do dpkg-deb -x "$deb" "$SIM_ROOT/neutral"; done
)
```

## Check the driver build

- [Isaac Sim 5.1 Python packages](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
  require CPython 3.11 and glibc 2.35 or later on Linux. Its
  [requirements page](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
  lists 580.65.06 as the tested Linux x86-64 driver. The
  [RoboDojo CUDA 12.8 Docker recipe](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/docker/README.md)
  calls for 570 or newer. CUDA minor-version compatibility has
  [limitations for PTX and newer driver features](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
- The installed Kit file can supply a more specific RTX check. For schema 1
  the tool reads Linux x86-64 blocked ranges as `min <= version < max`.
  A recommendation alone never triggers a failure. In the examined 5.1.0.0
  package the RTX block ends at 535.129.03 and the recommendation is 535.161.07.
  This only describes that file. A missing or malformed file explicitly
  requested with `--kit-rules` fails the check. When omitted, the result is null.
- [NVIDIA publishes 535.179](https://download.nvidia.com/XFree86/Linux-x86_64/535.179/)
  as an exact release. The SHA-256 of its
  [64-bit-only archive](https://download.nvidia.com/XFree86/Linux-x86_64/535.179/NVIDIA-Linux-x86_64-535.179-no-compat32.run.sha256sum)
  is `067e9111e7dc23d5254297d880acf9103f610ee42f804c2899af972620a508d8`.
  The tool pins 14 files from that verified archive, including the existing
  CUDA and NVML libraries. For any other driver, `sha256_expected` is zero.
  Verify the vendor package and its provenance separately for such builds.
- The [Fast-RUA graphics preparation](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/scripts/install/sim/robodojo/install.sh)
  illustrates the exact-version requirement. Prefer an authorized container
  runtime that supplies matching graphics and compute libraries. For a
  compute-only installation, keep any permitted extracted graphics files
  private. Leave the mounted CUDA and NVML libraries in place. Preserve the
  SONAME links, `nvoptix.bin`, the EGL vendor manifest and a single Vulkan ICD
  pointing to `libGLX_nvidia.so.0`. The 535.179 archive already contains this ICD
  and has no standalone `libnvidia-gpucomp`. A fixed copy list for a newer
  release can fail here. Never rename a different build to pass a version check.
- The neutral Vulkan loader and GLVND dispatch libraries come from the OS.
  Include `libvulkan.so.1`, `libEGL.so.1`, `libGL.so.1`, `libGLU.so.1`,
  `libXt.so.6` and their dependencies. Keep private library and manifest
  overrides scoped to the child. Set `LD_LIBRARY_PATH` in the same order as
  `--lib-dir`, point both `VK_ICD_FILENAMES` and `VK_DRIVER_FILES` at one
  [Vulkan driver manifest](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderDriverInterface.md)
  for old and new loaders, and point `__EGL_VENDOR_LIBRARY_FILENAMES` at the
  matching EGL manifest. An ICD selects a driver and can still expose many GPUs.

### Optional private graphics files for 535.179 only

Skip this section when the container runtime supplies the graphics stack.
For an authorized compute-only image whose kernel module and mounted CUDA
and NVML libraries are **exactly 535.179**, the following stages the matching
graphics files without executing the archive, installer or any driver.
It requires `curl`, GNU tar, coreutils and `zstd`. The payload starts on
line 1060 of this particular verified archive. Never use this offset or
file list for a different package. Run in the fresh staging directory only.

```bash
set -euo pipefail
umask 077
RUNFILE=NVIDIA-Linux-x86_64-535.179-no-compat32.run
ARCHIVE="$SIM_ROOT/$RUNFILE"
test ! -e "$ARCHIVE"
curl --fail --location --proto '=https' --output "$ARCHIVE" \
  "https://download.nvidia.com/XFree86/Linux-x86_64/535.179/$RUNFILE"
SHA=067e9111e7dc23d5254297d880acf9103f610ee42f804c2899af972620a508d8
printf '%s  %s\n' "$SHA" "$ARCHIVE" | sha256sum --check -
GRAPHICS="$SIM_ROOT/graphics-535.179"
mkdir "$GRAPHICS"
tail -n +1060 "$ARCHIVE" | zstd -dc | \
  tar -x -C "$GRAPHICS" --no-same-owner --no-same-permissions -f - -- \
    nvidia_icd.json 10_nvidia.json nvoptix.bin libnvidia-api.so.1 \
    lib{EGL_nvidia,GLX_nvidia,GLESv1_CM_nvidia,GLESv2_nvidia,nvoptix}.so.535.179 \
    libnvidia-{eglcore,glcore,glsi,glvkspirv,ngx,rtcore,tls,vulkan-producer}.so.535.179
(
  cd "$GRAPHICS"
  for lib in libEGL_nvidia libGLX_nvidia; do ln -s "$lib.so.535.179" "$lib.so.0"; done
  for lib in libnvoptix libnvidia-ngx libGLESv1_CM_nvidia; do ln -s "$lib.so.535.179" "$lib.so.1"; done
  ln -s libGLESv2_nvidia.so.535.179 libGLESv2_nvidia.so.2
)
```

Use `GRAPHICS="$SIM_ROOT/graphics-535.179"` and `--require-pins` for this
profile. In the reference setup both manifests passed, all 14 file hashes
matched and the static dependency walk covered 40 files. Other images can
have a different dependency count.

## Isolate one allocated GPU

Use a single-GPU runtime reserved by the operator. Record its UUID, PCI
address and Linux minor privately. Use an exclusive scheduler allocation
where possible. A conservative local guard samples three times at least
two seconds apart and stops on missing data, changes of identity, any GPU
process, utilization above 2% or memory use of 512 MiB or more. Sampling
cannot reserve a device. Honor any stricter checks in the chosen launcher.

With [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html),
request exactly one UUID and the `compute,graphics,utility` driver capabilities
at container creation. The example assumes an approved, prepared image with
the same base Python, a writable private runtime directory, no inherited
GPU handles and a source directory containing `tools/`. It opens an interactive
shell. Use only after allocation and authorization. Run it from the staging
shell with `GPU_UUID`, `GPU_MINOR` and `IMAGE` supplied by the operator.

**First interactive import only.** The inspected 5.1.0.0 wheel's
`isaacsim/kit/kit_app.py` records the operator's decision in its own package
directory. A writable home alone is insufficient. For a fresh private venv,
add the following argument before `--entrypoint` for the first interactive
shell only. It lets Kit persist its own confirmation. Leave shared or
vendor-managed installations untouched. Never create or copy the marker
manually. After [handling the prompt](#hand-off-to-the-native-launcher),
exit and reopen the normal read-only shell, then repeat the runtime checks.

```text
--mount "type=bind,src=$ISAACSIM/kit,dst=$ISAACSIM/kit"
```

```bash
set -euo pipefail
[[ ${GPU_UUID:?} =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]
[[ ${GPU_MINOR:?} =~ ^[0-9]+$ ]]
mkdir -p "$SIM_ROOT/runtime"
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  --gpus "device=${GPU_UUID:?}" --env NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
  --env GPU_UUID="$GPU_UUID" --env GPU_MINOR="${GPU_MINOR:?}" --env SIM_ROOT="$SIM_ROOT" \
  --mount "type=bind,src=$PWD,dst=/src,readonly" --workdir /src \
  --mount "type=bind,src=$SIM_ROOT,dst=$SIM_ROOT,readonly" \
  --mount "type=bind,src=$SIM_ROOT/runtime,dst=$SIM_ROOT/runtime" \
  --entrypoint /bin/bash "${IMAGE:?}" --noprofile --norc
```

For sites with unprivileged mount namespaces, the equivalent isolation uses
a private user, mount, network and PID namespace, a new `/dev` with only one
numbered NVIDIA device plus `nvidiactl` and `nvidia-uvm`, no inherited GPU
file descriptors, no capabilities and no extra device mounts. Keep driver
libraries, manifests, the venv, source and assets read-only. Allow writes
only to private runtime, temporary and output directories. Leave host device
permissions unchanged. Check that the isolated management tools report the
same single GPU if required by the launcher.

[Kit's Linux guide](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/107.3.0/guide/linux_troubleshooting.html)
explains why CUDA visibility and management indices do not determine Vulkan
numbering. A CUDA mask or one ICD alone can still expose multiple GPUs to
Vulkan. Under separate authorization, verify one Vulkan physical device and
match its UUID and PCI address to the reservation before creating a logical
device. Stop if identity or isolation is uncertain. Never try a different GPU
automatically.

## Configure the runtime shell

Inside the isolated shell, repeat the [path block](#define-the-paths)
from `ROBODOJO_ROOT` through `LAB_SOURCE`. Set `GRAPHICS`, `LOADER`, `NV_ICD`
and `NV_EGL` for the image. The defaults below use Ubuntu system directories.
When using the optional directories above, set
`GRAPHICS="$SIM_ROOT/graphics-535.179"`, `NV_ICD="$GRAPHICS/nvidia_icd.json"`,
`NV_EGL="$GRAPHICS/10_nvidia.json"` and
`LOADER="$SIM_ROOT/neutral/usr/lib/x86_64-linux-gnu"` as appropriate **before**
running this block. Keep all changes local to this child shell.

```bash
set -euo pipefail
umask 077
unset PYTHONHOME
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$SIM_ROOT/runtime/home" TMPDIR="$SIM_ROOT/runtime/tmp"
export XDG_RUNTIME_DIR="$HOME/run" XDG_CACHE_HOME="$HOME/.cache"
export XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share"
export OMNI_USER_CONFIG_PATH="$XDG_CONFIG_HOME" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" OPTIX_CACHE_PATH="$XDG_CACHE_HOME/optix"
mkdir -p "$XDG_RUNTIME_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
  "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH" "$KIT_ROOT" "$TMPDIR"
test "$(stat -c %a "$XDG_RUNTIME_DIR")" = 700
export VIRTUAL_ENV="$SIM_ROOT/venv" PATH="$SIM_ROOT/venv/bin:$PATH"
export ROBODOJO_EVAL_LAYOUT_SET=0 CUDA_VISIBLE_DEVICES="${GPU_UUID:?}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
GRAPHICS=${GRAPHICS:-/usr/lib/x86_64-linux-gnu}
LOADER=${LOADER:-/usr/lib/x86_64-linux-gnu}
NV_ICD=${NV_ICD:-/usr/share/vulkan/icd.d/nvidia_icd.json}
NV_EGL=${NV_EGL:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
export VK_DRIVER_FILES="$NV_ICD" VK_ICD_FILENAMES="$NV_ICD"
export __EGL_VENDOR_LIBRARY_FILENAMES="$NV_EGL"
LIB_DIRS=()
for dir in "$GRAPHICS" "$LOADER"; do
  if [[ "$dir" != /usr/lib/x86_64-linux-gnu ]]; then LIB_DIRS+=("$dir"); fi
done
LIB_DIRS+=("$SITE/nvidia/cuda_runtime/lib" "$SITE/nvidia/cuda_nvrtc/lib")
LD_LIBRARY_PATH=$(IFS=:; printf '%s' "${LIB_DIRS[*]}")
export LD_LIBRARY_PATH
PYTHONPATH="$EXTRAS:$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab:$ROBODOJO_ROOT/third_party/curobo"
for extension in "$LAB_SOURCE"/*; do
  if [[ -d "$extension" ]]; then PYTHONPATH+=":$extension"; fi
done
export PYTHONPATH
test -f "$LAB_SOURCE/isaaclab/config/extension.toml"
test -f "$KIT_COPY"
"$PY" -B -S -c 'import sys; assert sys.flags.utf8_mode and sys.getfilesystemencoding() == "utf-8"'
```

The explicit `PYTHONPATH` loads the checked-out source and the overlay.
Keep the venv's site packages enabled for the simulator. The offline
helpers below use `-I -B -S` to avoid importing packages or startup hooks.

## Run the offline check

[bench_isaac_check.py](../../tools/bench_isaac_check.py) requires Linux,
Python 3.10+ and GNU `/usr/bin/readelf`. It reads regular files, ELF metadata
and device-node metadata. It never calls CUDA, NVML, Vulkan, `nvidia-smi` or
Isaac Sim. It does no downloads, installation, license acceptance, GPU
selection or reservation.

For the configured CPython 3.11 runtime, use the same library search order
as the child and check both driver manifests and the installed Kit rules.

```bash
CHECK=(tools/bench_isaac_check.py --require-python --expect-minor "${GPU_MINOR:?}"
       --icd "$NV_ICD" --egl-vendor "$NV_EGL"
       --kit-rules "$ISAACSIM/kit/driver-requirements.json")
for dir in "${LIB_DIRS[@]}"; do CHECK+=(--lib-dir "$dir"); done
if [[ "$GRAPHICS" == "$SIM_ROOT/graphics-535.179" ]]; then CHECK+=(--require-pins); fi
"$PY" -I -B -S "${CHECK[@]}"
```

For an early check before installing Isaac Sim, omit `--kit-rules` and use
the intended interpreter. On a standard Ubuntu image with one device and
the default ICD, a minimal check is `python3.11 -I -B -S tools/bench_isaac_check.py --require-python`.

Add `--require-pins` to reject a build without a built-in SHA-256 profile.
For a different deployment, replace the example directories with the actual
mounts. This profile expects Vulkan and EGL manifests using the bare
`libGLX_nvidia.so.0` and `libEGL_nvidia.so.0` SONAMEs respectively. Manifests
with absolute library paths fall outside this checker's supported layout.

Exit 0 means the requested static checks passed. Exit 2 indicates a problem.
The JSON omits host paths, GPU UUIDs and process lists. The tool ignores shell
library overrides and checks the first regular file in the specified directories,
then the standard Ubuntu x86-64 library directories. It checks ELF class, machine,
SONAME and recursive `DT_NEEDED` dependencies. It cannot predict every plugin
loaded at run time, library search changes made by Kit, device-cgroup access,
other processes' activity, successful GPU initialization or a rendered frame.
`gpu_idle_checked` and `runtime_tested` therefore stay false. The device check is
deliberately strict for a private headless namespace. It requires one numbered
NVIDIA character device plus control and UVM nodes, with no DRM card or render
nodes or inherited NVIDIA, DRM or UVM file descriptors. It rejects extra GPU
or DRM character devices under other names directly in `/dev` and fails if it
cannot list an existing `/dev/dri`. It checks only the current process's
descriptors with `fstat`. Audit other mount points separately. A host with
desktop graphics can fail that profile even when its drivers work.

| JSON diagnostic | What to inspect |
| --- | --- |
| `device_namespace` | Check the assigned device minor, character devices and inherited file descriptors. Close inherited GPU handles before entering a fresh namespace. |
| `nvidia_glx_icd` or `nvidia_egl_vendor` | Check the selected manifest type, version and library name. Vulkan and EGL have different files. |
| `library_check` | Read `libraries.missing`, `invalid` and `mismatched`. Check the first file in search order, its links, and the availability of GNU readelf. |
| `no_sha256_profile` | Obtain hashes from the official exact-version package before relying on a different build. |
| `unreadable_kit_rules` or `kit_rtx_driver_blocked` | Check the installed Kit version and rule file. Leave driver verification enabled. |
| `cpython_3_11` or `linux_x86_64_glibc_2_35` | Check the actual simulator interpreter, architecture and libc inside the target container. |

## Hand off to the native launcher

Once the static check and separately authorized identity and idle checks
pass, handle any first-import license prompt interactively with the same
private venv in the [first interactive shell](#isolate-one-allocated-gpu).
Run `"$PY" -B -c 'import isaacsim'` manually from a terminal and review
any prompt in person. Stop on refusal or an unresolved prompt. This is a
runtime import outside the offline checks. Return to the read-only setup
before launching a simulation.

Follow [native operation](native.md) for launch, the required `--run` and
`--socket` arguments, output and shutdown. Use a short socket path in a
private directory with mode 0700 shared with the client. Use `"$PY"` with
the following environment-specific options.

| Option | Value inside the isolated runtime |
| --- | --- |
| `--repo-root` | `"$ROBODOJO_ROOT"` containing `Assets/` |
| `--experience` | `"$KIT_COPY"`, the separate verified file |
| `--portable-root` | `"$KIT_ROOT"`, dedicated writable Kit data |
| `--material-cache` | `"$MATERIAL_CACHE"`, the parent of the remote host directory |

[The launcher](../../tools/bench_native_frame.py) supplies
`--ext-folder "$LAB_SOURCE"` when given the external experience. Kit uses
this path to find `isaaclab/config/extension.toml` independently of Python's
import path. [AppLauncher](https://github.com/yuechen0614/IsaacLab/blob/afca7b09d60d8beb9c1cb28b43066499940b969b/source/isaaclab/isaaclab/app/app_launcher.py)
splits Kit arguments on whitespace. For extension failures, inspect the
earliest solver error and check the mounted path, importer version and
three local extension caches before changing Python packages.

The launcher uses `--headless --enable_cameras --device cpu`, enables
`isaacsim.replicator.behavior` and `isaacsim.sensors.camera` and sets
`--/app/extensions/registryEnabled=false`. RTX and CUDA still need a GPU.
Kit uses `--/renderer/multiGpu/enabled=false`, `--/renderer/activeGpu=0`
and `--/physics/cudaDevice=0`. The zero is local to the verified device
namespace. Confirm scene reset, advancing physics, fresh camera frames
and material resolution before reporting success. Keep raw logs private
and check GPU release on exit.

## CPU-only regression tests

Run from the source root with CPython 3.11. These tests use synthetic fixtures
and require no simulator installation, GPU or license response.

```bash
python3.11 -B -S -m unittest discover -s tests -p test_bench_isaac_check.py -v
```
