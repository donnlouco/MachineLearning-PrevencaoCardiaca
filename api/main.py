import json
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.limpeza import limpar

BASE_DIR = Path(__file__).resolve().parent.parent
PIPELINE_PATH = BASE_DIR / "models" / "pipeline.joblib"
META_PATH = BASE_DIR / "models" / "modelo.json"

AVISO_RESPONSAVEL = (
    "Ferramenta de apoio educacional/preventivo baseada em dados históricos; "
    "não constitui diagnóstico médico nem substitui avaliação cardiológica profissional. "
    "Em caso de dor no peito, falta de ar ou mal-estar súbito, procure atendimento médico/SAMU (192)."
)

app = FastAPI(
    title="API Prevenção Cardíaca — Entrega 4",
    version="1.0.0",
    description="API de triagem preventiva baseada em dados domésticos/smartwatch e sintomas básicos.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not PIPELINE_PATH.exists() or not META_PATH.exists():
    raise RuntimeError(
        "Artefatos ausentes em models/. Execute o notebook 02_modelo.ipynb para gerar "
        "models/pipeline.joblib e models/modelo.json antes de subir a API."
    )

PIPELINE = joblib.load(PIPELINE_PATH)
META = json.loads(META_PATH.read_text(encoding="utf-8"))


class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: Optional[int] = Field(
        None,
        ge=18,
        le=100,
        description="Idade em anos (18 a 100).",
    )
    Sex: Optional[Literal["M", "F"]] = Field(
        None,
        description="Sexo biológico no dataset ('M' ou 'F').",
    )
    ChestPainType: Optional[Literal["TA", "ATA", "NAP", "ASY"]] = Field(
        None,
        description="Tipo de dor no peito ('TA', 'ATA', 'NAP', 'ASY').",
    )
    MaxHR: Optional[int] = Field(
        None,
        ge=60,
        le=220,
        description="Frequência cardíaca máxima atingida em bpm (60 a 220).",
    )
    ExerciseAngina: Optional[Literal["Y", "N"]] = Field(
        None,
        description="Angina induzida por exercício ('Y' ou 'N').",
    )


class Saida(BaseModel):
    previsao: str
    rotulo: str
    confianca: float
    modelo: str
    aviso: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "modelo": META.get("versao", "svc-v1"),
        "armazena_dados_usuario": False,
    }


@app.get("/modelo")
def modelo_info() -> dict:
    return {
        "versao": META.get("versao"),
        "algoritmo": META.get("algoritmo"),
        "metrica_principal": META.get("metrica_principal"),
        "restricao": META.get("restricao"),
        "cv_treino": META.get("cv_treino"),
        "teste": META.get("teste"),
        "rotulos": META.get("rotulos"),
        "entradas": META.get("entradas"),
        "aviso": AVISO_RESPONSAVEL,
    }


@app.post("/predict", response_model=Saida)
def predict(entrada: Entrada) -> Saida:
    try:
        # 1. Dados validados pelo Pydantic -> DataFrame
        df_raw = pd.DataFrame([entrada.model_dump()])

        # 2. Mesma limpeza determinística usada no treino/teste
        df_limpo = limpar(df_raw)

        # 3. Mesmas colunas esperadas pelo modelo, na mesma ordem
        colunas_esperadas = list(META["entradas"].keys())
        for col in colunas_esperadas:
            if col not in df_limpo.columns:
                df_limpo[col] = None
        df_alinhado = df_limpo.reindex(columns=colunas_esperadas)

        # 4. Previsão e confiança (não gravamos dados do usuário)
        probs = PIPELINE.predict_proba(df_alinhado)[0]
        idx_pred = int(probs.argmax())
        classe_pred = str(PIPELINE.classes_[idx_pred])
        rotulo_legivel = META.get("rotulos", {}).get(
            classe_pred,
            "com doença cardíaca" if classe_pred == "1" else "sem doença cardíaca",
        )
        confianca = round(float(probs[idx_pred]), 3)

        return Saida(
            previsao=classe_pred,
            rotulo=rotulo_legivel,
            confianca=confianca,
            modelo=str(META.get("versao", "svc-v1")),
            aviso=AVISO_RESPONSAVEL,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha ao processar previsão: {exc}") from exc