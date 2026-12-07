import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

ROTULOS_SEXO = {
    "M": "Masculino",
    "F": "Feminino",
}

ROTULOS_DOR_PEITO = {
    "ATA": "Dor no peito atípica (desconforto leve ou fora do padrão clássico)",
    "NAP": "Dor não anginosa (pontada ou dor muscular/não cardíaca)",
    "TA": "Angina típica (aperto/queimação no peito ligado a esforço ou estresse)",
    "ASY": "Sem dor no peito relatada (assintomático em avaliação clínica)",
}

ROTULOS_ANGINA = {
    "N": "Não",
    "Y": "Sim",
}

MENSAGENS = {
    "1": (
        "Sinal de alerta: padrão compatível com maior risco de doença cardíaca",
        "As informações inseridas se aproximam de registros associados a doença cardíaca na base clínica avaliada. "
        "Recomenda-se procurar avaliação médica para exames adequados.",
    ),
    "0": (
        "Sem sinal de alerta elevado no padrão avaliado",
        "As informações inseridas se aproximam de registros sem doença cardíaca na base clínica avaliada. "
        "Isso não afasta riscos individuais nem substitui acompanhamento médico periódico.",
    ),
}

st.set_page_config(
    page_title="Triagem Preventiva Cardíaca",
    page_icon="❤️",
    layout="centered",
)

st.markdown("## Triagem Preventiva de Risco Cardíaco")
st.caption("Preencha os 4 campos abaixo com informações básicas e sintomas percebidos.")

st.warning(
    "**Aviso importante:** Esta ferramenta é apenas de apoio educacional/preventivo e **não** faz "
    "diagnóstico médico nem substitui consulta ou exames. Nenhum dado digitado é salvo."
)

with st.form("formulario_triagem"):
    idade = st.number_input(
        "Idade (anos)",
        min_value=18,
        max_value=100,
        value=45,
        step=1,
    )

    sexo_label = st.selectbox(
        "Sexo biológico (conforme base de referência)",
        options=list(ROTULOS_SEXO.values()),
        index=0,
    )

    dor_label = st.selectbox(
        "Tipo de dor ou desconforto no peito",
        options=list(ROTULOS_DOR_PEITO.values()),
        index=0,
    )

    st.caption(
        "ℹ️ **Como interpretar as opções acima:** Este modelo foi treinado com dados de pacientes "
        "que passaram por investigação cardiológica. Na base hospitalar, registros marcados como "
        "*'Sem dor no peito relatada (assintomático)'* incluem casos de alteração cardíaca silenciosa "
        "(sem dor), por isso essa opção pode elevar o sinal de alerta mesmo sem dor aparente."
    )

    angina_label = st.selectbox(
        "Sente dor ou aperto no peito ao fazer esforço físico?",
        options=list(ROTULOS_ANGINA.values()),
        index=0,
    )

    enviar = st.form_submit_button("Calcular avaliação")

if enviar:
    sexo_cod = next(k for k, v in ROTULOS_SEXO.items() if v == sexo_label)
    dor_cod = next(k for k, v in ROTULOS_DOR_PEITO.items() if v == dor_label)
    angina_cod = next(k for k, v in ROTULOS_ANGINA.items() if v == angina_label)

    dados = {
        "Age": int(idade),
        "Sex": sexo_cod,
        "ChestPainType": dor_cod,
        "ExerciseAngina": angina_cod,
    }

    try:
        resp = requests.post(f"{API_URL}/predict", json=dados, timeout=10)
    except requests.exceptions.RequestException:
        st.error(
            "Não foi possível conectar à API agora. Verifique se o servidor FastAPI está rodando "
            "em http://127.0.0.1:8000 e tente novamente."
        )
        st.stop()

    if resp.status_code == 422:
        st.error("Alguns campos precisam de ajuste antes do cálculo:")
        for erro in resp.json().get("detail", []):
            campo = erro.get("loc", ["campo"])[-1]
            msg = erro.get("msg", "Valor inválido.")
            st.warning(f"Campo **{campo}**: {msg}")
        st.stop()

    if resp.status_code != 200:
        st.error("O serviço encontrou um problema ao processar a solicitação. Tente novamente em instantes.")
        st.stop()

    resultado = resp.json()
    classe = str(resultado["previsao"])
    confianca_pct = float(resultado["confianca"]) * 100
    versao_modelo = resultado.get("modelo", "v2")
    aviso_api = resultado.get("aviso", "")

    titulo, descricao = MENSAGENS.get(
        classe,
        (f"Resultado: {resultado.get('rotulo', classe)}", "Avaliação concluída pelo modelo."),
    )

    st.divider()
    if classe == "1":
        st.error(f"### {titulo}")
    else:
        st.success(f"### {titulo}")

    st.write(descricao)
    st.metric("Confiança estimada do modelo", f"{confianca_pct:.1f}%")
    st.caption(f"Versão do modelo: `{versao_modelo}`")

    if aviso_api:
        st.info(aviso_api)