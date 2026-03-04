# HealthIA

## Sobre o projeto
O HealthIA é uma automatização para apoio ao diagnóstico de doenças com base em sintomas informados em texto.

O projeto **não tem objetivo de substituir profissionais de saúde** (como médicos, enfermeiros e farmacêuticos).  
Ele existe para **auxiliar a prática clínica**, sugerindo hipóteses de diagnóstico a partir de sintomas recorrentes.

## Como funciona (resumo)
- A API recebe os sintomas.
- O texto é vetorizado com TF-IDF.
- Um modelo de Machine Learning (XGBoost) faz a predição do diagnóstico provável.

## Como executar
1. (Opcional) Ative seu ambiente virtual.
2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute a API com:

```bash
uvicorn main:app
```

4. Acesse no navegador:
- `http://127.0.0.1:8000/docs` (Swagger)

## Endpoint principal
- `GET /predict/?sintomas=...`

Exemplo:

```text
/predict/?sintomas=febre,dor no corpo,cansaco
```
