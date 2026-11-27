# Pré-processamento de Dados CAN-Bus (Atividade 2)

Pipeline de pré-processamento paralelo em Python baseado nas etapas de *Feature Engineering* do artigo *"This Car is Mine!: Automobile Theft Countermeasure Leveraging Driver Identification with Generative Adversarial Networks"* (arXiv:1911.09870).

## Etapas Implementadas
1. **Filtragem de variáveis não influentes:** Remoção de colunas com valores ausentes (Regra 1) e variância/desvio padrão igual a zero (Regra 3).
2. **Exclusão de redundâncias:** Remoção de features altamente correlacionadas ($|r| > 0.95$).
3. **Normalização Min-Max:** Escalonamento das variáveis para o intervalo $[0, 1]$.
4. **Janelamento Deslizante (*Sliding Window*):** Fatiamento da série temporal em janelas fixas de 33 segundos com processamento paralelo (`ProcessPoolExecutor`).

## Estrutura do Projeto

    ├── data/
    │   ├── All_1.csv              # Dataset bruto (Motorista A - IEEE DataPort)
    │   └── All_1_processed.csv    # Dataset limpo, normalizado e janelado
    ├── src/
    │   └── preprocess.py          # Script principal com paralelismo e medição de tempo
    ├── requirements.txt           # Dependências Python
    ├── Dockerfile                 # Imagem do ambiente de execução
    └── docker-compose.yml         # Orquestração do contêiner e volumes

## Como Executar

### Opção 1: Via Docker Compose (Recomendado)

    docker compose up --build

### Opção 2: Via Ambiente Virtual (`venv`)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python src/preprocess.py

## Métricas de Execução
- **Entrada:** 1.928 linhas × 51 colunas
- **Features selecionadas:** 26
- **Saída:** 62.568 linhas (janelas de 33s)
- **Paralelismo:** 12 workers
- **Tempo médio:** ~2,0s – 2,3s
