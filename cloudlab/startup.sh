#!/usr/bin/env bash
# Boot-time setup for the Medusa CloudLab profile (cloudlab/profile.py). Runs as root on
# every node, once; reruns are no-ops. Installs and builds every dependency into the
# repository checkout at /local/repository, hands it to the experiment's user, and writes
# /local/medusa-ready when done. Progress: /local/logs/medusa-setup.log.
set -uo pipefail

REPO=/local/repository
READY=/local/medusa-ready
LOG_DIR=/local/logs
mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/medusa-setup.log" 2>&1
echo "==== $(date -Is) medusa setup on $(hostname -s)"

if [[ -f $READY ]]; then
    echo "already set up"
    exit 0
fi

# The experiment's creator owns the checkout, so runs can write build/ and the data files.
USER_NAME="$(geni-get user_urn 2>/dev/null | awk -F+ '{print $NF}')"
if [[ -z "$USER_NAME" ]]; then
    USER_NAME="$(ls /users | head -n 1)"
fi
echo "user: $USER_NAME"

export DEBIAN_FRONTEND=noninteractive
apt-get update
# Python for the drivers and plots; LaTeX because the figures render their text with it.
apt-get install -y python3-numpy python3-matplotlib python3-pandas python3-scipy \
    texlive-latex-base texlive-latex-recommended texlive-fonts-recommended cm-super \
    dvipng ghostscript iperf3

cd "$REPO" || exit 1
chown -R "$USER_NAME:" "$REPO"
# The paper's runs had transparent huge pages enabled; setup.sh only changes this when asked.
if ! sudo -u "$USER_NAME" -H env CDOUGH_ENABLE_THP=1 bash -c "cd $REPO && ./scripts/setup/setup.sh"; then
    echo "!! setup.sh failed; see above"
    exit 1
fi
# startmpc is the launcher every run uses; put it on every user's PATH, including the
# non-interactive ssh sessions it is invoked through on node1.
ln -sf "$REPO/include/backend/nocopy_communicator/startmpc/startmpc" /usr/local/bin/startmpc

touch "$READY"
echo "==== $(date -Is) done"
