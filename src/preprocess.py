import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

WINDOW_SIZE = 33  # Janela fixa de 33 segundos (1 amostra/segundo)
CORR_THRESHOLD = 0.95


def _build_windows_chunk(args):
    """Função executada em paralelo para fatiar janelas deslizantes de 33s."""
    data_values, feature_cols, start_idx, end_idx, window_size = args
    chunks = []

    for win_id in range(start_idx, end_idx):
        window = data_values[win_id : win_id + window_size]
        df_win = pd.DataFrame(window, columns=feature_cols)
        df_win.insert(0, "step_sec", range(window_size))
        df_win.insert(0, "window_id", win_id)
        chunks.append(df_win)

    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def preprocess_can_data(input_path: str, output_path: str, n_workers: int | None = None):
    t_start = time.perf_counter()

    # 1. Leitura dos dados brutos
    df = pd.read_csv(input_path)
    print(f"[1/5] Dados carregados: {df.shape[0]} linhas x {df.shape[1]} colunas")

    # Separa apenas colunas numéricas (ignora colunas de texto como 'Class')
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df_num = df[numeric_cols].copy()

    # 2. Filtragem de variáveis não influentes (Regras 1 e 3 do artigo)
    # Regra 1: Remove colunas com valores ausentes (NaN)
    df_num = df_num.dropna(axis=1, how="any")

    # Regra 3: Remove colunas com variância/desvio padrão igual a zero (constantes/zeros)
    stds = df_num.std()
    valid_cols = stds[stds > 0].index.tolist()
    df_num = df_num[valid_cols]
    print(f"[2/5] Após remoção de nulos e invariantes: {df_num.shape[1]} features")

    # 3. Exclusão de features altamente correlacionadas (|corr| > 0.95)
    corr_matrix = df_num.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [
        col for col in upper_tri.columns if any(upper_tri[col] > CORR_THRESHOLD)
    ]
    df_num = df_num.drop(columns=to_drop)
    feature_cols = df_num.columns.tolist()
    print(f"[3/5] Após remoção de correlação > {CORR_THRESHOLD}: {len(feature_cols)} features")

    # 4. Normalização Min-Max: (X - min) / (max - min)
    col_min = df_num.min()
    col_max = df_num.max()
    denom = (col_max - col_min).replace(0, 1)  # Evita divisão por zero
    df_norm = (df_num - col_min) / denom
    print("[4/5] Normalização Min-Max concluída")

    # 5. Sliding Window (33s) com processamento paralelo
    data_values = df_norm.to_numpy(dtype=np.float32)
    total_windows = len(data_values) - WINDOW_SIZE + 1

    if total_windows <= 0:
        raise ValueError(f"O arquivo precisa ter ao menos {WINDOW_SIZE} linhas.")

    workers = n_workers or os.cpu_count() or 2
    indices = np.linspace(0, total_windows, workers + 1, dtype=int)
    tasks = [
        (data_values, feature_cols, indices[i], indices[i + 1], WINDOW_SIZE)
        for i in range(workers)
        if indices[i] < indices[i + 1]
    ]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_build_windows_chunk, tasks))

    df_final = pd.concat(results, ignore_index=True)

    # Exporta resultado para CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path, index=False)

    t_elapsed = time.perf_counter() - t_start
    print(f"[5/5] Arquivo salvo em: {output_path} ({df_final.shape[0]} linhas)")
    print(f"Workers utilizados: {workers}")
    print(f"Tempo total de processamento: {t_elapsed:.4f} segundos")


if __name__ == "__main__":
    INPUT_CSV = os.getenv("INPUT_CSV", "data/All_1.csv")
    OUTPUT_CSV = os.getenv("OUTPUT_CSV", "data/All_1_processed.csv")
    preprocess_can_data(INPUT_CSV, OUTPUT_CSV)