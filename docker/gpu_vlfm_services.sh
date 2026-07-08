#!/usr/bin/env bash
# Show GPU memory for vlfm_gs related processes only.
# Run on the HOST (not inside a container):
#   bash docker/gpu_vlfm_services.sh
#   bash docker/gpu_vlfm_services.sh --docker-only
#   watch -n 2 bash docker/gpu_vlfm_services.sh
set -euo pipefail

DOCKER_ONLY=0
if [[ "${1:-}" == "--docker-only" ]]; then
  DOCKER_ONLY=1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. Run this script on the host, not inside Docker."
  exit 1
fi

declare -A PORT_SERVICE=(
  [12181]="GroundingDINO"
  [12182]="BLIP2-ITM"
  [12183]="MobileSAM"
  [12184]="YOLOv7"
  [18080]="gsplat-service"
)

declare -A SEEN_PIDS=()
declare -A PID_SERVICE=()

add_pid() {
  local pid="$1"
  local service="${2:-}"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  SEEN_PIDS["$pid"]=1
  if [[ -n "$service" ]]; then
    PID_SERVICE["$pid"]="$service"
  fi
}

pid_cmdline() {
  local pid="$1"
  tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
}

is_vlfm_worker_cmd() {
  local cmd="$1"
  [[ "$cmd" == *cursorsandbox* ]] && return 1
  [[ "$cmd" == *docker-compose* ]] && return 1
  [[ "$cmd" == *launch_vlm_servers.sh* ]] && return 1
  [[ "$cmd" == *multiprocessing.resource_tracker* ]] && return 1
  [[ "$cmd" == *multiprocessing.forkserver* ]] && return 1
  [[ "$cmd" == *" -m vlfm."* ]] || [[ "$cmd" == *" -m vlfm/run"* ]]
}

port_from_cmdline() {
  local cmd="$1"
  if [[ "$cmd" =~ --port[[:space:]]+([0-9]+) ]]; then
    echo "${BASH_REMATCH[1]}"
  fi
}

service_from_cmdline() {
  local cmd="$1"
  case "$cmd" in
    *vlfm.vlm.grounding_dino*) echo "GroundingDINO" ;;
    *vlfm.vlm.blip2itm*) echo "BLIP2-ITM" ;;
    *vlfm.vlm.sam*) echo "MobileSAM" ;;
    *vlfm.vlm.yolov7*) echo "YOLOv7" ;;
    *vlfm.gs_active_perception.gsplat_service*) echo "gsplat-service" ;;
    *" -m vlfm.run"*|*" -m vlfm/run"*) echo "Habitat-eval" ;;
    *) echo "" ;;
  esac
}

pid_from_port() {
  local port="$1"
  local line pid

  if command -v ss >/dev/null 2>&1; then
    line="$(ss -tlnp 2>/dev/null | grep -E ":${port}([^0-9]|$)" | head -1 || true)"
    if [[ -n "$line" ]]; then
      pid="$(sed -n 's/.*pid=\([0-9]*\).*/\1/p' <<<"$line" | head -1)"
      if [[ -n "$pid" ]]; then
        echo "$pid"
        return 0
      fi
    fi
  fi

  if command -v lsof >/dev/null 2>&1; then
    pid="$(lsof -iTCP:"${port}" -sTCP:LISTEN -t 2>/dev/null | head -1 || true)"
    if [[ -n "$pid" ]]; then
      echo "$pid"
      return 0
    fi
  fi

  return 1
}

docker_name_for_pid() {
  local pid="$1"
  local cid name

  if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
    return 0
  fi

  while read -r cid name; do
    [[ -n "$cid" ]] || continue
    if docker top "$cid" -eo pid 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$pid"; then
      echo "$name"
      return 0
    fi
  done < <(docker ps --filter ancestor=vlfm:habitat0.2.4 --format '{{.ID}} {{.Names}}' 2>/dev/null; \
           docker ps --filter ancestor=vlfm:gsplat-service --format '{{.ID}} {{.Names}}' 2>/dev/null)
}

collect_vlfm_pids() {
  local port pid cmd service listen_port

  # pgrep works for root-owned Docker/host-network processes where ss/lsof hide PIDs.
  local patterns=(
    'vlfm\.vlm\.grounding_dino'
    'vlfm\.vlm\.blip2itm'
    'vlfm\.vlm\.sam'
    'vlfm\.vlm\.yolov7'
    'vlfm\.gs_active_perception\.gsplat_service'
    'python -m vlfm\.run'
    'python3 -m vlfm\.run'
  )

  for pattern in "${patterns[@]}"; do
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      cmd="$(pid_cmdline "$pid")"
      is_vlfm_worker_cmd "$cmd" || continue
      service="$(service_from_cmdline "$cmd")"
      [[ -n "$service" ]] || continue
      listen_port="$(port_from_cmdline "$cmd")"
      if [[ -n "$listen_port" && -n "${PORT_SERVICE[$listen_port]:-}" ]]; then
        add_pid "$pid" "${PORT_SERVICE[$listen_port]} :${listen_port}"
      else
        add_pid "$pid" "$service"
      fi
    done < <(pgrep -f "$pattern" 2>/dev/null || true)
  done

  # Fallback: when ss/lsof can see the listener PID (usually user-owned processes).
  for port in "${!PORT_SERVICE[@]}"; do
    if pid="$(pid_from_port "$port" 2>/dev/null || true)" && [[ -n "$pid" ]]; then
      cmd="$(pid_cmdline "$pid")"
      if is_vlfm_worker_cmd "$cmd"; then
        add_pid "$pid" "${PORT_SERVICE[$port]} :${port}"
      fi
    fi
  done
}

pid_rank() {
  local pid="$1"
  local cmd="$2"
  local service="$3"
  local rank=0

  if [[ "$cmd" == */opt/conda/envs/vlfm/bin/python* ]]; then
    rank=$((rank + 100))
  elif [[ "$cmd" == *python3\ -m\ vlfm.gs_active_perception.gsplat_service* ]]; then
    rank=$((rank + 100))
  fi
  if [[ -n "${GPU_MEM[$pid]:-}" ]]; then
    rank=$((rank + 50))
  fi
  for port in "${!PORT_SERVICE[@]}"; do
    if [[ "$service" == "${PORT_SERVICE[$port]} :${port}" ]]; then
      listener="$(pid_from_port "$port" 2>/dev/null || true)"
      if [[ -n "$listener" && "$listener" == "$pid" ]]; then
        rank=$((rank + 200))
      fi
      break
    fi
  done
  echo "$rank"
}

dedupe_service_pids() {
  local pid service cmd key best_pid best_rank rank
  declare -A GROUP_BEST_PID=()
  declare -A GROUP_BEST_RANK=()

  for pid in "${!SEEN_PIDS[@]}"; do
    service="${PID_SERVICE[$pid]:-}"
    [[ -n "$service" ]] || continue
    [[ "$service" == *" :"* ]] || continue
    key="$service"
    cmd="$(pid_cmdline "$pid")"
    rank="$(pid_rank "$pid" "$cmd" "$service")"
    best_pid="${GROUP_BEST_PID[$key]:-}"
    if [[ -z "$best_pid" ]]; then
      GROUP_BEST_PID["$key"]="$pid"
      GROUP_BEST_RANK["$key"]="$rank"
      continue
    fi
    best_rank="${GROUP_BEST_RANK[$key]}"
    if (( rank > best_rank )) || { (( rank == best_rank )) && (( pid < best_pid )); }; then
      unset 'SEEN_PIDS[$best_pid]'
      GROUP_BEST_PID["$key"]="$pid"
      GROUP_BEST_RANK["$key"]="$rank"
    else
      unset 'SEEN_PIDS[$pid]'
    fi
  done
}

declare -A GPU_UUID_INDEX=()
while IFS=',' read -r index uuid; do
  index="${index// /}"
  uuid="${uuid// /}"
  GPU_UUID_INDEX["$uuid"]="$index"
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)

declare -A GPU_MEM=()
declare -A GPU_UUID_FOR_PID=()
while IFS=',' read -r pid uuid mem; do
  pid="${pid// /}"
  uuid="${uuid// /}"
  mem="${mem// /}"
  GPU_MEM["$pid"]="$mem"
  GPU_UUID_FOR_PID["$pid"]="$uuid"
done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null || true)

collect_vlfm_pids
dedupe_service_pids

if [[ "${#SEEN_PIDS[@]}" -eq 0 ]]; then
  echo "No vlfm_gs related processes found."
  echo "Start services first:"
  echo "  bash docker/run_gsplat_service_host.sh"
  echo "  bash docker/run_vlm_servers_host.sh"
  echo "  docker compose ... run --rm vlfm bash -lc 'python -m vlfm.run ...'"
  exit 0
fi

printf "%-20s %-8s %-6s %-12s %-22s %s\n" "SERVICE" "PID" "GPU" "VRAM(MiB)" "CONTAINER" "CMD"
printf "%-20s %-8s %-6s %-12s %-22s %s\n" "-------" "---" "---" "--------" "---------" "---"

sorted_pids=()
while read -r pid; do
  sorted_pids+=("$pid")
done < <(printf '%s\n' "${!SEEN_PIDS[@]}" | sort -n)

declare -A GPU_TOTAL_VLFM=()

for pid in "${sorted_pids[@]}"; do
  cmd="$(pid_cmdline "$pid")"
  [[ -n "$cmd" ]] || continue

  container="$(docker_name_for_pid "$pid" || true)"
  if [[ "$DOCKER_ONLY" -eq 1 && -z "$container" ]]; then
    continue
  fi

  service="${PID_SERVICE[$pid]:-}"
  if [[ -z "$service" ]]; then
    service="$(service_from_cmdline "$cmd")"
    [[ -n "$service" ]] || continue
  fi

  container="${container:--}"

  gpu="?"
  vram="N/A"
  if [[ -n "${GPU_MEM[$pid]:-}" ]]; then
    vram="${GPU_MEM[$pid]}"
    uuid="${GPU_UUID_FOR_PID[$pid]:-}"
    if [[ -n "$uuid" && -n "${GPU_UUID_INDEX[$uuid]:-}" ]]; then
      gpu="${GPU_UUID_INDEX[$uuid]}"
      GPU_TOTAL_VLFM["$gpu"]=$(( ${GPU_TOTAL_VLFM[$gpu]:-0} + vram ))
    fi
  elif [[ "$service" == Habitat-eval ]]; then
    vram="EGL/graphics"
  fi

  short_cmd="$(awk '{print substr($0,1,68)}' <<<"$cmd")"
  printf "%-20s %-8s %-6s %-12s %-22s %s\n" "$service" "$pid" "$gpu" "$vram" "$container" "$short_cmd"
done

echo ""
echo "=== vlfm_gs VRAM subtotal by GPU (compute apps only) ==="
if [[ "${#GPU_TOTAL_VLFM[@]}" -eq 0 ]]; then
  echo "No compute-app VRAM entries. Habitat-eval often shows as EGL/graphics and is not itemized here."
else
  for gpu in $(printf '%s\n' "${!GPU_TOTAL_VLFM[@]}" | sort -n); do
    echo "GPU ${gpu}: ${GPU_TOTAL_VLFM[$gpu]} MiB (vlfm compute processes only)"
  done
fi
