import pandas as pd


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica limpeza determinística linha a linha antes da divisão treino/teste
    e também na entrada da API (Entrega 4):
    - Remove colunas que exigem exames clínicos especializados, exames de sangue
      ou aparelho de pressão (fora do escopo doméstico / smartwatch).
    """
    df = df.copy()
    colunas_excluidas = [
        "RestingECG",
        "Oldpeak",
        "ST_Slope",
        "RestingBP",
        "Cholesterol",
        "FastingBS",
    ]
    return df.drop(columns=[c for c in colunas_excluidas if c in df.columns])
