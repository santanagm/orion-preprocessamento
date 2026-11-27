# Pré-processamento de Dados CAN-Bus (Atividade 2)

Pipeline de pré-processamento paralelo em Python, baseado nas etapas de *Feature Engineering* do artigo *"This Car is Mine!: Automobile Theft Countermeasure Leveraging Driver Identification with Generative Adversarial Networks"* (arXiv:1911.09870).

O objetivo é transformar um arquivo bruto de dados do CAN bus de um veículo em um CSV pronto para uso em aprendizagem de máquina.

## Dados

- Dataset: *This Car is Mine!: Driver Pattern Dataset extracted from CAN-bus* (IEEE DataPort):
  https://ieee-dataport.org/open-access/car-mine-driver-pattern-dataset-extracted-can-bus
- Arquivo utilizado: `ThisCarIsMine/A/All_1.csv` (motorista A), salvo em `data/All_1.csv`.
- Para usar outro arquivo, altere a variável de ambiente `INPUT_CSV`.

## Etapas implementadas

1. **Filtragem de variáveis não influentes:** remoção de colunas com valores ausentes (Regra 1) e com desvio padrão igual a zero (Regra 3).
2. **Exclusão de redundâncias:** remoção de features altamente correlacionadas (|r| > 0,95).
3. **Normalização Min-Max:** escalonamento de cada feature para o intervalo [0, 1].
4. **Janela deslizante (*sliding window*):** fatiamento da série temporal em janelas de 33 segundos, com processamento paralelo (`ProcessPoolExecutor`).

### Suposições e decisões

- **Regra 2 do artigo não aplicada:** ela compara features entre motoristas diferentes, e este trabalho usa um único arquivo (um motorista).
- **Regra 1:** foi adotado um critério conservador, removendo qualquer coluna com valor ausente.
- **Passo da janela:** o artigo não o especifica; foi usado passo de 1 segundo (janelas sobrepostas).
- **Normalização:** Min-Max global por feature, calculado sobre o arquivo inteiro antes do janelamento.
- Colunas não numéricas ou de rótulo/tempo (`Class`, `Time`) não são tratadas como features.

## Formato da saída

CSV em formato longo, com uma linha por segundo dentro de cada janela:

| Coluna | Descrição |
|---|---|
| `window_id` | identificador da janela (0 a N−1) |
| `step_sec` | segundo dentro da janela (0 a 32) |
| demais colunas | features selecionadas, normalizadas em [0, 1] |

Cada janela ocupa 33 linhas consecutivas.

## Estrutura do projeto

```
├── data/
│   ├── All_1.csv              # Dataset bruto (motorista A, IEEE DataPort)
│   └── All_1_processed.csv    # Dataset limpo, normalizado e janelado
├── src/
│   └── preprocess.py          # Script principal (paralelismo e medição de tempo)
├── requirements.txt           # Dependências Python
├── Dockerfile                 # Imagem do ambiente de execução
└── docker-compose.yml         # Orquestração do contêiner e volumes
```

## Como executar

### Opção 1: Docker Compose (recomendado)

```bash
docker compose up --build
```

Para escolher o número de workers (0 ou omitido = todos os núcleos):

```bash
N_WORKERS=1 docker compose up --build
N_WORKERS=12 docker compose up --build
```

### Opção 2: Ambiente virtual (`venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/preprocess.py
```

Com número de workers definido:

```bash
N_WORKERS=4 python src/preprocess.py
```

## Variáveis de ambiente

| Variável | Padrão | Descrição |
|---|---|---|
| `INPUT_CSV` | `data/All_1.csv` | CSV de entrada |
| `OUTPUT_CSV` | `data/All_1_processed.csv` | CSV de saída |
| `N_WORKERS` | `0` | Número de processos (0 = todos os núcleos) |

## Métricas de execução

- **Entrada:** 1.928 linhas × 51 colunas
- **Features selecionadas:** 26 (confirmar após a execução)
- **Saída:** 62.568 linhas (1.896 janelas × 33 segundos)

### Comparação de tempo

| Workers | Tempo das janelas (s) | Tempo total (s) |
|---|---|---|
| 1 | _preencher_ | _preencher_ |
| 12 | _preencher_ | _preencher_ |

> Como o arquivo é pequeno (1.928 linhas), o custo de criar e comunicar processos pode ser comparável ao ganho do paralelismo. O ganho tende a crescer com arquivos maiores.

Os tempos foram medidos com `time.perf_counter()` e são impressos no final da execução.

## Reprodutibilidade

O ambiente é reproduzível de duas formas: `venv` com `requirements.txt` e imagem Docker (`Dockerfile` + `docker-compose.yml`).
