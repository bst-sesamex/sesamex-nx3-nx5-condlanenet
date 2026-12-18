#!/bin/sh
set -e

REPO_ROOT="$(cd ../.. && pwd)"
ENGINE="${BST_BSNN_TARGET_ENGINE:-auto}"
# shellcheck source=/dev/null
. "$REPO_ROOT/tools/lib/prebuild_engine.sh"

DEVICE=""
VARIANT="condlanenet-resnet18-lane"
BENCH=""

append_file_content() {
    file_path="$1"
    if [ -r "$file_path" ]; then
        file_content=$(tr '\000' '\n' < "$file_path" 2>/dev/null)
        if [ -n "$file_content" ]; then
            SYSTEM_INFO="$SYSTEM_INFO
$file_content"
        fi
    fi
}

detect_device_from_system() {
    SYSTEM_INFO=""

    append_file_content "/proc/device-tree/compatible"
    append_file_content "/proc/device-tree/model"
    append_file_content "/sys/firmware/devicetree/base/compatible"
    append_file_content "/sys/firmware/devicetree/base/model"
    append_file_content "/etc/os-release"

    uname_info=$(uname -a 2>/dev/null)
    if [ -n "$uname_info" ]; then
        SYSTEM_INFO="$SYSTEM_INFO
$uname_info"
    fi

    system_info_lc=$(printf "%s" "$SYSTEM_INFO" | tr '[:upper:]' '[:lower:]')

    case "$system_info_lc" in
        *a2000*)
            echo "A2000"
            return 0
            ;;
        *a1000*)
            echo "A1000"
            return 0
            ;;
        *c1200*)
            echo "C1200"
            return 0
            ;;
    esac

    return 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -A1000)
            DEVICE="A1000"
            shift
            ;;
        -C1200)
            DEVICE="C1200"
            shift
            ;;
        -A2000)
            DEVICE="A2000"
            shift
            ;;
        --variant)
            VARIANT="$2"
            shift 2
            ;;
        --bench)
            BENCH="--bench $2"
            shift 2
            ;;
        --engine)
            ENGINE="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [-C1200] [--variant condlanenet-resnet18-lane|condlanenet-resnet34-lane|condlanenet-resnet101-lane] [--bench N] [--engine auto|top|lite]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$DEVICE" ]; then
    DEVICE=$(detect_device_from_system || true)
fi

if [ -z "$DEVICE" ]; then
    DEVICE="C1200"
    echo "[Warning] Unable to detect device, fallback to C1200 models"
fi

echo "[Info] Device: $DEVICE"
case "$DEVICE" in
    A1000) PLATFORM_DIR="a1000" ;;
    A2000) PLATFORM_DIR="a2000" ;;
    *)     PLATFORM_DIR="c1200" ;;
esac
MODEL_DIR="../../model/${PLATFORM_DIR}/${VARIANT}-${PLATFORM_DIR}"
echo "============== Running CondLaneNet (CULane) ${VARIANT} (${DEVICE}) =============="
echo "[Info] Model directory: $MODEL_DIR"
mkdir -p ./output
benchmark_engine_finalize
# test image: 1280x720 camera frame -> crop 0,160,1280,720 (CULane frames use the default crop 0,270,1640,590)
./prebuild/app/condlanenet-culane -i ../../test_data/0352_19.jpg -m "$MODEL_DIR" -o ./output/${VARIANT}_inferresult.jpg --crop 0,160,1280,720 -e "$ENGINE" $BENCH
