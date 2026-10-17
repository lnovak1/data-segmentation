# Conta IBM Quantum e execução do gate no processador quântico

O braço `celo2_qibm` usa a função do gate **medida num processador quântico real da IBM**.
O circuito treinado é executado numa grade de 256 (2 qubits) ou 512 (3 qubits) pontos de
entrada, com 1.024 shots cada. Os coeficientes de Fourier ajustados a essas medidas são
usados no treino (spec 2026-10-17 §6). O custo é de cerca de **1,5 + 3 minutos de QPU**.

## 1. Criar a conta (você faz)

1. Crie uma conta em <https://quantum.cloud.ibm.com> no plano gratuito **Open Plan**, que dá
   10 minutos de QPU a cada 28 dias.
2. Desde março de 2026, quem usa o Open Plan pode pedir **180 minutos extras por 12 meses**.
   Peça; é a nossa margem de segurança.
3. Opcional: o programa **IBM Quantum Credits** dá mais tempo, mas só aceita pedidos de
   professores/pesquisadores efetivos. O pedido teria de ser feito pelo seu orientador.

## 2. Salvar a credencial na máquina que vai enviar os jobs (você faz)

Copie a API key e o CRN da sua instância no painel da IBM e rode, **você mesmo**, no
terminal da máquina que vai enviar os jobs:

```bash
training/.venv/bin/python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=input('API key: '), instance=input('CRN da instância: '), set_as_default=True)"
```

Regras:

- **Nunca** coloque a chave no repositório, em arquivos de configuração, em logs ou no chat.
- O código do projeto nunca lê nem grava a chave. Ele só chama `QiskitRuntimeService()`, que
  usa a conta salva acima.

Verifique sem revelar nada:

```bash
training/.venv/bin/python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; print([b.name for b in S().backends()])"
```

## 3. Ensaio sem gastar minutos

Depois do pré-treino dos gates (`gates/celo2_q2/`, `gates/celo2_q3/`):

```bash
training/.venv/bin/python training/scripts/run_ibm_gate.py --arm celo2_q2 --dry-run
```

O ensaio transpila para um backend Heron simulado e executa o circuito lógico localmente.
O resultado vai para `results/quantum_hw/celo2_q2-dryrun/`.

## 4. Execução real

```bash
training/.venv/bin/python training/scripts/run_ibm_gate.py --arm celo2_q2
```

Rode **dentro do `tmux`**. O script mostra o backend e quantas execuções vai gastar, e
**só envia depois que você digitar `yes`**. Se a conexão cair depois do envio, **não** rode de
novo: o script recusa, para não gastar minutos duas vezes. Recolha o mesmo job com o id que
ficou em `results/quantum_hw/<arm>/job.json`:

```bash
training/.venv/bin/python training/scripts/run_ibm_gate.py --arm celo2_q2 --job-id <id>
```

 Repita para `--arm celo2_q3`. No Open Plan a fila pode levar horas; o screen
na GPU pode rodar enquanto isso.

Os resultados ficam em `results/quantum_hw/<arm>/`:

- o job id;
- o circuito ISA (`.qpy` e o desenho);
- a calibração dos qubits usados (T1, T2, erros);
- as medidas;
- `fourier_hw.json`, com R², RMSE e distância em relação ao simulador.

Eles nunca são sobrescritos sem `--force`. O job id vai no artigo.

## 5. Quanto tempo resta

Veja no painel da IBM (*Usage*). Se o tempo acabar, o braço `celo2_qibm` espera a renovação
dos 28 dias ou os minutos extras. Os outros braços não dependem disso.
