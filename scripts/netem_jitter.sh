#!/usr/bin/env bash
# Apply variable delay (jitter) using Linux tc/netem.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage:
  sudo ./netem_jitter.sh <interface> <jitter_ms> [base_delay_ms]
  sudo ./netem_jitter.sh <interface> clear

Examples:
  sudo ./netem_jitter.sh enp3s0 10
  sudo ./netem_jitter.sh enp3s0 30 50
  sudo ./netem_jitter.sh enp3s0 50 50
  sudo ./netem_jitter.sh enp3s0 clear

The default base delay is 50 ms. The jitter value is the delay variation
used by netem (with a normal distribution). The impairment affects egress.
USAGE
}

fail() { echo "Error: $*" >&2; exit 1; }

[[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
iface=$1
jitter=$2
base_delay=${3:-50}

(( EUID == 0 )) || fail "run this script with sudo/root."
command -v tc >/dev/null 2>&1 || fail "'tc' is not installed (Ubuntu: sudo apt install iproute2)."
[[ -d "/sys/class/net/$iface" ]] || fail "network interface '$iface' does not exist."

if [[ $jitter == clear ]]; then
    [[ $# -eq 2 ]] || fail "do not specify a base delay when clearing."
    tc qdisc del dev "$iface" root 2>/dev/null || true
    echo "Removed the root qdisc from $iface."
    exit 0
fi

[[ $jitter =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "jitter must be a non-negative number of milliseconds."
[[ $base_delay =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "base delay must be a non-negative number of milliseconds."
tc qdisc replace dev "$iface" root netem delay "${base_delay}ms" "${jitter}ms" distribution normal
echo "Applied ${base_delay} ms base delay with ${jitter} ms normal-distribution variation to $iface."
