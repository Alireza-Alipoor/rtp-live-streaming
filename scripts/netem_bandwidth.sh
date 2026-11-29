#!/usr/bin/env bash
# Limit egress bandwidth using Linux tc/netem.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage:
  sudo ./netem_bandwidth.sh <interface> <rate_mbps>
  sudo ./netem_bandwidth.sh <interface> clear

Examples:
  sudo ./netem_bandwidth.sh enp3s0 1
  sudo ./netem_bandwidth.sh enp3s0 2
  sudo ./netem_bandwidth.sh enp3s0 5
  sudo ./netem_bandwidth.sh enp3s0 clear

The rate limit is applied to egress traffic on the selected interface.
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

[[ $value =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "bandwidth must be a positive number of Mbps."
awk -v n="$value" 'BEGIN { exit !(n > 0) }' || fail "bandwidth must be greater than zero."
tc qdisc replace dev "$iface" root netem rate "${value}mbit"
echo "Limited egress bandwidth on $iface to ${value} Mbps."
