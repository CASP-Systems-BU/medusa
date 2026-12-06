# Medusa artifact image: Ubuntu 24.04 with every dependency of CryptDough/Medusa built at
# the pinned versions in scripts/setup/ (libOTe, cryptoTools, secure-join, NTL 11.6.0,
# Blaze), plus the Python and LaTeX packages that the drivers and figure scripts use.
#
#   docker build -t medusa-ae .                                  # about 30-60 minutes
#   docker run --rm -it medusa-ae                                # one container, both parties
#   docker compose up -d && docker compose exec node0 bash       # two containers, see
#                                                                # docker-compose.yml
#
# Inside, the repository is at /home/medusa/medusa and build/ is the working directory,
# so `../scripts/run_experiment.py -p 2 -s same ed_idash -a "-L 1000"` runs as is.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo ca-certificates git openssh-server openssh-client \
        python3-numpy python3-matplotlib python3-pandas python3-scipy \
        texlive-latex-base texlive-latex-recommended texlive-fonts-recommended cm-super \
        dvipng ghostscript iperf3 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user with passwordless sudo, as on CloudLab: setup.sh installs packages through
# sudo, and MPI refuses to run as root.
RUN useradd -m -s /bin/bash medusa \
    && echo 'medusa ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/medusa \
    && chmod 0440 /etc/sudoers.d/medusa
USER medusa
WORKDIR /home/medusa/medusa

# Dependencies first, from the setup scripts alone, so editing the sources does not
# invalidate this (long) layer.
COPY --chown=medusa:medusa scripts/setup/ scripts/setup/
RUN ./scripts/setup/setup.sh && sudo rm -rf /var/lib/apt/lists/*

COPY --chown=medusa:medusa . .
RUN sudo ln -sf /home/medusa/medusa/include/backend/nocopy_communicator/startmpc/startmpc \
        /usr/local/bin/startmpc \
    && mkdir -p build

# Key for the two-container setup (docker-compose.yml), where node0 reaches node1 and
# itself over ssh, as on a cluster. Both containers share this image and so this key; it is
# for this local test harness only.
RUN mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 \
    && cp ~/.ssh/id_ed25519.pub ~/.ssh/authorized_keys \
    && printf 'Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n' > ~/.ssh/config \
    && chmod 600 ~/.ssh/config ~/.ssh/authorized_keys

ENV PATH=/home/medusa/bin:$PATH
WORKDIR /home/medusa/medusa/build
CMD ["bash"]
