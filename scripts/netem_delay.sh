#!/usr/bin/env bash
# Apply a fixed one-way delay using Linux tc/netem.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage:
  sudo ./netem_delay.sh <interface> <delay_ms>
  sudo ./netem_delay.sh <interface> clear

Examples:
  sudo ./netem_delay.sh enp3s0 50
  sudo ./netem_delay.sh enp3s0 100
  sudo ./netem_delay.sh enp3s0 clear

The delay is applied to egress traffic on the selected interface.
USAGE
}

fail() { echo "Error: $*" >&2; exit 1; }

[[ $# -eq 2 ]] || { usage >&2; exit 2; }
iface=$1
value=$2

(( EUID == 0 )) || fail "run this script with sudo/root."
command -v tc >/dev/null 2>&1 || fail "'tc' is not installed (Ubuntu: sudo apt install iproute2)."
[[ -d "/sys/class/net/$iface" ]] || fail "network interface '$iface' does not exist."

if [[ $value == clear ]]; then
    tc qdisc del dev "$iface" root 2>/dev/null || true
    echo "Removed the root qdisc from $iface."
    exit 0
fi

[[ $value =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "delay must be a non-negative number of milliseconds."
tc qdisc replace dev "$iface" root netem delay "${value}ms"
echo "Applied ${value} ms egress delay to $iface."
