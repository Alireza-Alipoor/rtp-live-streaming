#!/usr/bin/env bash
# Apply random packet loss using Linux tc/netem.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage:
  sudo ./netem_loss.sh <interface> <loss_percent>
  sudo ./netem_loss.sh <interface> clear

Examples:
  sudo ./netem_loss.sh enp3s0 1
  sudo ./netem_loss.sh enp3s0 2
  sudo ./netem_loss.sh enp3s0 5
  sudo ./netem_loss.sh enp3s0 clear

Packet loss is applied independently to egress packets on the interface.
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

[[ $value =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "loss must be a percentage between 0 and 100."
awk -v n="$value" 'BEGIN { exit !(n >= 0 && n <= 100) }' || fail "loss must be between 0 and 100 percent."
tc qdisc replace dev "$iface" root netem loss "${value}%"
echo "Applied ${value}% random egress packet loss to $iface."
