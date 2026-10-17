# Treino remoto na RTX 5070 (Windows + WSL2), controlado pelo Mac

O desenvolvimento e os testes rodam no Mac. Os experimentos rodam no PC com a RTX 5070,
dentro do **WSL2 Ubuntu**, acessado do Mac por **Tailscale + SSH**. O código vai por `rsync`,
os jobs rodam em `tmux` e os resultados voltam por `rsync`.

Rode cada comando abaixo **um de cada vez**.

## 1. No Windows

Instale o driver NVIDIA mais recente do Windows. A RTX 5070 (arquitetura Blackwell) precisa
de suporte a **CUDA 12.8 ou mais novo**. **Não** instale driver NVIDIA dentro do WSL: o WSL
usa o driver do Windows.

Instale o Ubuntu no WSL2 (PowerShell como administrador):

```bash
wsl --install -d Ubuntu-24.04
```

Em *Configurações → Sistema → Energia*, defina "Nunca" para suspender quando estiver na
tomada. Um treino de vários dias não pode ser interrompido pela suspensão.

## 2. Dentro do Ubuntu (WSL)

Confirme que a GPU aparece:

```bash
nvidia-smi
```

Ative o systemd (necessário para o Tailscale). Edite `/etc/wsl.conf`:

```bash
sudo nano /etc/wsl.conf
```

Coloque:

```
[boot]
systemd=true
```

Depois, no PowerShell, reinicie o WSL:

```bash
wsl --shutdown
```

Instale o Tailscale e ative o SSH dele:

```bash
curl -fsSL https://tailscale.com/install.sh | sh
```

```bash
sudo tailscale up --ssh
```

Instale as ferramentas básicas:

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip tmux rsync git
```

## 3. Copiar o código (no Mac)

Troque `<pc>` pelo nome da máquina no Tailscale.

```bash
rsync -av --delete --exclude .venv --exclude __pycache__ training/ <pc>:~/dental_segmentation/training/
```

## 4. Ambiente Python (no PC)

```bash
cd ~/dental_segmentation && python3 -m venv training/.venv
```

Instale o PyTorch com CUDA. Use a versão de CUDA compatível com o driver; a RTX 5070 exige
`cu128` ou mais novo.

```bash
training/.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```bash
training/.venv/bin/pip install -e "training[dev,ibm]"
```

## 5. Copiar os dados (no Mac)

O PC só precisa dos caches e das máscaras. As imagens originais ficam no Mac. Gere antes os
dois caches no Mac:

```bash
training/.venv/bin/python training/scripts/prepare_cariesxrays.py cache --data data/cariesxrays --long-side 1536
```

```bash
training/.venv/bin/python training/scripts/prepare_cariesxrays.py cache --data data/cariesxrays --long-side 768
```

```bash
rsync -avP data/cariesxrays/cache_1536 data/cariesxrays/cache_768 data/cariesxrays/masks_box data/cariesxrays/boxes.json data/cariesxrays/splits.json data/cariesxrays/groups.json data/cariesxrays/prep_report.json <pc>:~/dental_segmentation/data/cariesxrays/
```

Depois, quando existir o export COCO do especialista, copie o arquivo exato que a
configuração vai usar (`eval.expert_coco`).

## 6. Verificar (no Mac)

```bash
ssh <pc> 'cd ~/dental_segmentation && training/.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"'
```

```bash
ssh <pc> 'cd ~/dental_segmentation && training/.venv/bin/pytest training/tests -q -m "not network"'
```

## 7. Rodar e acompanhar

Entre no PC e abra uma sessão `tmux`; ela sobrevive à queda do SSH:

```bash
ssh <pc>
```

```bash
tmux new -s study
```

Dentro do tmux, rode os comandos do estudo a partir de `~/dental_segmentation`
(`training/scripts/sweep.py ...`). Para sair sem parar nada: `Ctrl-b` e depois `d`. Para
voltar: `tmux attach -t study`.

TensorBoard, para acompanhar ao vivo (abra `http://<pc>:6006` no Mac):

```bash
training/.venv/bin/tensorboard --logdir runs --host 0.0.0.0 --port 6006
```

## 8. Trazer os resultados (no Mac)

```bash
rsync -avP <pc>:~/dental_segmentation/runs <pc>:~/dental_segmentation/results <pc>:~/dental_segmentation/gates ./
```

Faça backup de `runs/`, `results/` e `gates/`: eles **não** vão para o git.
