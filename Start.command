#!/bin/zsh
# Launch only the local menu. No training room opens without a menu choice.
cd -- "${0:A:h}" || exit 1
python3 -B start.py
result=$?
if [[ -t 0 ]]; then
    read -r "?Нажмите Enter, чтобы закрыть окно. "
fi
exit "$result"
