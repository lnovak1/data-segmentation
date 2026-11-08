# Servidor de treino no PC com a RTX 5070 (Windows + WSL2)

O PC roda o **servidor de treino**: o MLflow (resultados e fila de jobs) e o *worker*, que executa os jobs um de
cada vez. Você submete os jobs do Mac (`segstudy submit …`) e acompanha tudo no MLflow, pelo Tailscale.
Rode cada comando abaixo **um de cada vez**.

## 1. No Windows

Instale o driver NVIDIA mais recente. A RTX 5070 (Blackwell) precisa de suporte a **CUDA 12.8 ou mais novo**.
**Não** instale driver NVIDIA dentro do WSL: o WSL usa o driver do Windows.

Instale o Ubuntu 24.04 no WSL2 (PowerShell como administrador):

```bash
wsl --install -d Ubuntu-24.04
```

## 2. Dentro do Ubuntu: systemd (o Tailscale precisa)

```bash
sudo nano /etc/wsl.conf
```

Coloque:

```
[boot]
systemd=true
```

Depois, no PowerShell:

```bash
wsl --shutdown
```

**Não** ative o *mirrored networking* do WSL nem crie *port proxy*: o MLflow não tem login e deve ficar
acessível só pelo próprio Windows e pelo Tailscale.

## 3. Dentro do Ubuntu: bootstrap

Se o repositório for privado, crie uma *deploy key* só de leitura (no Ubuntu: `ssh-keygen -t ed25519`, e
cadastre a chave pública em GitHub → Settings → Deploy keys do repositório). Depois:

```bash
git clone git@github.com:lnovak1/data-segmentation.git ~/segstudy/repo
```

```bash
bash ~/segstudy/repo/server/wsl/bootstrap.sh git@github.com:lnovak1/data-segmentation.git
```

O script instala o `uv` e o Tailscale (instaladores oficiais), entra no seu tailnet com SSH, clona o
repositório em `~/segstudy/repo`, instala o ambiente travado com CUDA, confere que o JAX vê a GPU e baixa os
pesos fixados (encoder e Celo2, com verificação de hash).

## 4. Testes que só rodam no PC

Os testes de GPU e de paridade com o smp 0.6.0 não rodam no CI. Rode-os uma vez, antes da triagem. Primeiro,
gere a referência do smp 0.6.0 (instala o PyTorch de CPU só para isso):

```bash
cd ~/segstudy/repo && uv sync --locked --extra cuda --group parity
```

```bash
uv run --no-sync python tools/export_smp_reference.py --out ~/segstudy/data/smp_reference
```

Depois rode os testes em modo obrigatório (falham, em vez de serem pulados, se a GPU ou a referência faltarem):

```bash
SEGSTUDY_SMP_REFERENCE=~/segstudy/data/smp_reference SEGSTUDY_REQUIRE_GPU=1 SEGSTUDY_REQUIRE_PARITY=1 uv run --no-sync pytest -m "gpu or parity"
```

E volte ao ambiente de treino:

```bash
uv sync --locked --extra cuda
```

Anote o resultado em `docs/findings/` (data, versão do driver, resultado). Nenhum treino começa antes disso (D01).

## 5. No Windows: instalar o servidor

No PowerShell (usuário normal, não administrador):

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\<seu-usuario>\segstudy\repo\server\windows\install_server.ps1
```

O instalador confere o driver, o WSL, a GPU dentro do WSL e o bootstrap; copia os scripts para
`%LOCALAPPDATA%\segstudy\bin`; registra a tarefa agendada `segstudy-server` (inicia o servidor quando você
faz logon) e cria o atalho **segstudy server** na área de trabalho. Ele não muda nenhuma configuração de
energia, rede ou segurança.

Dê duplo clique no atalho. A janela mostra o MLflow (`http://localhost:5000`) e os jobs mais recentes, e
mantém o PC acordado enquanto estiver aberta. Para parar: `Ctrl+C` na janela ou `stop_server.bat`; o job em
andamento salva um checkpoint antes, e é retomado no próximo início.

## 6. Antes das rodadas longas

- **Windows Update:** defina o *horário ativo* ou pause as atualizações durante a triagem e a validação
  cruzada (≈ 2 dias). Depois de um reinício, a tarefa agendada só sobe o servidor quando alguém faz logon; o
  job interrompido é retomado do último checkpoint.
- **Backups:** depois de cada job, o banco do MLflow e os artefatos são copiados para `D:\segstudy-backup`
  (mude com `SEGSTUDY_BACKUP_DIR`). Se o disco D: não existir, o job termina normalmente e o erro aparece em
  `segstudy status`.

## 7. No Mac

Instale o Tailscale e entre no mesmo tailnet (`brew install --cask tailscale-app`, autorize a configuração de
VPN e faça login pelo ícone na barra de menus). Ache o nome completo do PC no tailnet: é a máquina `linux`
(o Ubuntu do WSL), não a `windows`.

```bash
/Applications/Tailscale.app/Contents/MacOS/Tailscale status
```

Use o nome **completo**, terminado em `.ts.net` (o sufixo do seu tailnet aparece no painel do Tailscale, em
DNS). O MLflow só aceita o nome do Ubuntu, endereços `100.x` e nomes `*.ts.net`: o nome curto do Tailscale
pode ser diferente do nome do Ubuntu (por exemplo `lnovak-1`, quando `lnovak` já é de outra máquina), e então
o MLflow responde `Invalid Host header`.

```bash
export SEGSTUDY_TRACKING_URI=http://<nome-do-pc>.<seu-tailnet>.ts.net:5000
```

```bash
uv run segstudy status
```

A interface do MLflow fica no mesmo endereço. Os comandos de cada etapa estão no `README.md` ("Reproduzir o
artigo").
