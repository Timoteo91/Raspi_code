#!/bin/bash
# Installation complète de Pilotage Instrumental sur le Raspberry Pi.
# À lancer UNE fois depuis le dossier du projet :   bash install.sh
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(whoami)"
MTX_DIR="$HOME/mediamtx"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"

echo "=== 1/5 Paquets système (caméra, ffmpeg) ==="
sudo apt update
sudo apt install -y python3-picamera2 python3-venv ffmpeg curl wget

echo "=== 2/5 Environnement Python + bibliothèques ==="
cd "$DIR"
if [ ! -d venv ]; then
    # --system-site-packages : pour voir picamera2, installé par apt
    python3 -m venv --system-site-packages venv
fi
./venv/bin/pip install --upgrade pip
./venv/bin/pip install "numpy<2" "opencv-python-headless==4.10.0.84" "mediapipe==0.10.18"

echo "=== 3/5 Modèle de reconnaissance de gestes ==="
if [ ! -f gesture_recognizer.task ]; then
    wget -O gesture_recognizer.task "$MODEL_URL"
fi

echo "=== 4/5 MediaMTX ==="
if [ ! -x "$MTX_DIR/mediamtx" ]; then
    mkdir -p "$MTX_DIR"
    VER=$(curl -s https://api.github.com/repos/bluenviron/mediamtx/releases/latest \
          | grep -o '"tag_name": *"[^"]*"' | cut -d'"' -f4)
    echo "Téléchargement de MediaMTX $VER"
    wget -O /tmp/mediamtx.tar.gz \
        "https://github.com/bluenviron/mediamtx/releases/download/${VER}/mediamtx_${VER}_linux_arm64.tar.gz"
    tar -xzf /tmp/mediamtx.tar.gz -C "$MTX_DIR"
fi

echo "=== 5/5 Démarrage automatique (services systemd) ==="
sudo tee /etc/systemd/system/mediamtx.service > /dev/null <<EOF
[Unit]
Description=MediaMTX (serveur video)
After=network.target

[Service]
User=$USER_NAME
WorkingDirectory=$MTX_DIR
ExecStart=$MTX_DIR/mediamtx $MTX_DIR/mediamtx.yml
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/pilotage.service > /dev/null <<EOF
[Unit]
Description=Pilotage Instrumental (camera + gestes)
After=mediamtx.service
Wants=mediamtx.service

[Service]
User=$USER_NAME
WorkingDirectory=$DIR
ExecStart=$DIR/venv/bin/python -u $DIR/pilotage_pi.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable mediamtx pilotage
sudo systemctl restart mediamtx pilotage

echo ""
echo "=============================================="
echo " Installation terminée !"
echo " Sur ton PC (même réseau), ouvre dans un navigateur :"
echo "   http://$(hostname).local:8889/live"
echo " ou  http://$(hostname -I | awk '{print $1}'):8889/live"
echo ""
echo " Voir ce qui se passe :  journalctl -u pilotage -f"
echo "=============================================="
