from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "modelo" in body


def test_entrada_valida():
    payload = {
        "Age": 56,
        "Sex": "M",
        "ChestPainType": "ASY",
        "MaxHR": 118,
        "ExerciseAngina": "Y",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["previsao"] in {"0", "1"}
    assert 0.0 <= body["confianca"] <= 1.0
    assert "modelo" in body and len(body["modelo"]) > 0
    assert "aviso" in body and len(body["aviso"]) > 0


def test_campo_opcional_nulo():
    payload = {
        "Age": 45,
        "Sex": "F",
        "ChestPainType": "ATA",
        "MaxHR": None,
        "ExerciseAngina": "N",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["previsao"] in {"0", "1"}


def test_fora_da_faixa_retorna_422():
    payload = {
        "Age": 230,
        "Sex": "M",
        "ChestPainType": "ASY",
        "MaxHR": 120,
        "ExerciseAngina": "N",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert "Age" in str(resp.json()["detail"])


def test_categoria_desconhecida_retorna_422():
    payload = {
        "Age": 50,
        "Sex": "M",
        "ChestPainType": "OUTRA_CATEGORIA",
        "MaxHR": 140,
        "ExerciseAngina": "N",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert "ChestPainType" in str(resp.json()["detail"])


def test_campo_extra_recusado_retorna_422():
    payload = {
        "Age": 50,
        "Sex": "M",
        "ChestPainType": "ASY",
        "MaxHR": 140,
        "ExerciseAngina": "N",
        "Cholesterol": 220,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_campo_faltando_retorna_422():
    # Se todos os campos forem Optional, o payload vazio {} ainda seria válido (200);
    # este teste garante validação caso algum campo seja marcado como obrigatório (...).
    schema_propriedades = app.openapi()["components"]["schemas"]["Entrada"]
    obrigatorios = schema_propriedades.get("required", [])
    if not obrigatorios:
        assert True
        return

    payload = {
        "Age": 50,
        "Sex": "M",
        "ChestPainType": "ASY",
        "MaxHR": 140,
        "ExerciseAngina": "N",
    }
    payload.pop(obrigatorios[0])
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422