

from services.datasetService import dataset_completo
from services.vetorizacaoService import vetorizacao, encode_Y
from services.treinamentoService import acuracia_modelo, metricas_avaliacao_modelo
from services.treinamentoMsgService import acuracia_modelo_with_msg

from services.salvarmodelService import salvar_vetorizador, salvar_encoderY, salvar_modelo


def salvar_modelo_healthIA():
    salvar_modelo()

def salvar_vetorizador_healthIA():
    salvar_vetorizador()

def salvar_encoderY_healthIA():
    salvar_encoderY()

def prints_dataset():
    df = dataset_completo()
    print(df.head())
    print(df.info())
    print(df.describe())
    print(df['diagnostico'].value_counts())
    print(f"Total de amostras: {len(df)}")
    print(f"Total de linhas: {df.shape[0]} e colunas: {df.shape[1]}")
    return df




def prints_vetorizacao():
    X_tfidf = vetorizacao()
    print(X_tfidf)

def print_encodeY():
    Y_encoded = encode_Y()
    print(Y_encoded)

def acuracia_modelo_print():

    acuracia = acuracia_modelo()
    print(f"Acurácia do modelo: {acuracia:.2f}%")

def acuracia_modelo_commsg_print():
    acuracia = acuracia_modelo_with_msg()
    print(f"Acurácia do modelo: {acuracia:.2f}%")


def print_metricas_avaliacao_modelo():
    metricas = metricas_avaliacao_modelo()
    print(f"Acurácia: \t{metricas['acuracia']*100:.2f}%")
    print(f"Precisão: \t{metricas['precisao']*100:.2f}%")
    print(f"Recall:   \t{metricas['recall']*100:.2f}%")
    print(f"F1-Score: \t{metricas['f1_score']*100:.2f}%")


if __name__ == "__main__":
    pass
    # prints_dataset()
    # prints_vetorizacao()
    # print_encodeY()
    # acuracia_modelo_print()
    # acuracia_modelo_commsg_print()
    # print_metricas_avaliacao_modelo()
    # salvar_vetorizador_healthIA()
    # salvar_encoderY_healthIA()
    # salvar_modelo_healthIA()
