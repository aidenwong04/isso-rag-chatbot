#!/usr/bin/env bash
# Rewrites the model endpoint rule of k8s/network-policy.yaml: one /32
# ipBlock for each IPv4 address of the host in model.base_url, on the port
# of that URL (443 for https, 80 for http, unless the URL names one).
#
#   k8s/refresh-endpoint-ips.sh [kind cluster name, default hw3]
#   kubectl apply -k k8s/
#
# The host is resolved inside the KIND node container, the network where
# KIND runs, so the addresses are the ones the Pods will reach. Run it from
# the repository root whenever the endpoint changes or its addresses move
# (a connection timeout to the endpoint from an agent Pod is the sign).
set -euo pipefail

cluster="${1:-hw3}"
config=configs/hw3/dev.toml   # the three cluster configs share [model]
policy=k8s/network-policy.yaml

base_url=$(sed -nE 's/^base_url = "([^"]+)".*/\1/p' "$config")
if [[ ! "$base_url" =~ ^(https?)://([^/:]+)(:([0-9]+))?(/.*)?$ ]]; then
  echo "cannot parse model.base_url '$base_url' in $config" >&2
  exit 1
fi
scheme="${BASH_REMATCH[1]}"
host="${BASH_REMATCH[2]}"
port="${BASH_REMATCH[4]}"
if [[ -z "$port" ]]; then
  if [[ "$scheme" == https ]]; then port=443; else port=80; fi
fi

node="${cluster}-control-plane"
addresses=$(docker exec "$node" getent ahostsv4 "$host" | awk '{print $1}' | sort -u)
if [[ -z "$addresses" ]]; then
  echo "no IPv4 address for $host from the KIND node $node" >&2
  exit 1
fi

block=$(mktemp)
trap 'rm -f "$block"' EXIT
{
  echo "    # $host:$port, resolved on $(date -u +%Y-%m-%d) from the KIND node."
  echo "    - to:"
  for address in $addresses; do
    echo "        - ipBlock:"
    echo "            cidr: $address/32"
  done
  echo "      ports:"
  echo "        - protocol: TCP"
  echo "          port: $port"
} > "$block"

# Replace everything between the BEGIN and END markers with the new block.
updated=$(mktemp)
awk -v block="$block" '
  /# BEGIN endpoint \(generated\)/ { print; while ((getline line < block) > 0) print line; skip = 1; next }
  /# END endpoint \(generated\)/   { skip = 0 }
  !skip { print }
' "$policy" > "$updated"
mv "$updated" "$policy"

echo "$policy: $host:$port ->" $addresses
