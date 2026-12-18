#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
python="$(realpath ../..)/.venv/bin/python"
if [[ -f verified.json ]]; then
    echo "Study already verified."
    exit 0
fi
for name in local verify saia; do
    unit="dyadic-v6-$name"
    state=$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)
    if [[ "$state" == active || "$state" == activating ]]; then
        echo "$unit already running"
        continue
    fi
    if [[ "$state" == failed ]]; then
        systemctl --user reset-failed "$unit"
    fi
    command=("$python" -u "$PWD/batch.py" "$name")
    options=()
    if [[ "$name" == verify ]]; then
        command=("$python" -u "$PWD/verify.py")
    elif [[ "$name" == saia ]]; then
        if "$python" -c 'import csv,sys; rows=[x for x in csv.DictReader(open("index.csv")) if x["pair"]=="qwen" and x["status"]=="verified"];sys.exit(len(rows)!=180)'; then
            continue
        fi
        read -rsp 'SAIA key for Qwen: ' secret
        echo
        [[ -n "$secret" ]]
        keyfile=$(mktemp "$XDG_RUNTIME_DIR/dyadic-saia.XXXXXXXX")
        printf '%s' "$secret" > "$keyfile"
        unset secret
        options=(--property=RestartPreventExitStatus=78 --setenv=SAIA_TEMPORARY_KEY=1 --setenv=SAIA_KEY_PATH="$keyfile")
    fi
    systemd-run --user --unit="$unit" --working-directory="$PWD" --property=UMask=0077 \
        --property=Restart=on-failure --property=RestartSec=120 \
        --property="StandardOutput=append:$PWD/$name.log" --property="StandardError=append:$PWD/$name.log" \
        "${options[@]}" "${command[@]}"
done
