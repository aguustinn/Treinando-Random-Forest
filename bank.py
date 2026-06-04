import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import RandomOverSampler

df = pd.read_csv("bank.csv", sep=';')

encoders = {}

for coluna in df.columns:
    if df[coluna].dtype == 'object' and coluna != 'y':
        le = LabelEncoder()
        df[coluna] = le.fit_transform(df[coluna])
        encoders[coluna] = le

le_y = LabelEncoder()
df['y'] = le_y.fit_transform(df['y'])

X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

ros = RandomOverSampler(random_state=42)
X_train, y_train = ros.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

modelo = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
modelo.fit(X_train, y_train)

previsoes = modelo.predict(X_test)
acuracia = accuracy_score(y_test, previsoes)

print("\n=== RESULTADOS DO MODELO ===")
print(f"Método Estimador: {modelo.__class__.__name__}")
print(f"Acurácia Global: {acuracia:.4f}")
print("\nRelatório de Classificação:")
print(classification_report(y_test, previsoes))

joblib.dump(modelo, 'modelo_rf_banco.pkl')
joblib.dump(scaler, 'scaler_banco.pkl')
joblib.dump(encoders, 'encoders_banco.pkl')
joblib.dump(le_y, 'encoder_y_banco.pkl')

def modulo_de_inferencia(novos_dados_dict):
    """
    Recebe os dados de um cliente em dicionário, aplica as transformações 
    salvas durante o treino e retorna a previsão em texto.
    """
    modelo_carregado = joblib.load('modelo_rf_banco.pkl')
    scaler_carregado = joblib.load('scaler_banco.pkl')
    encoders_carregados = joblib.load('encoders_banco.pkl')
    le_y_carregado = joblib.load('encoder_y_banco.pkl')
    
    df_novo = pd.DataFrame([novos_dados_dict])
    
    for coluna in df_novo.columns:
        if coluna in encoders_carregados:
            le_salvo = encoders_carregados[coluna]
            df_novo[coluna] = le_salvo.transform(df_novo[coluna])
            
    X_novo_escalonado = scaler_carregado.transform(df_novo)
    previsao_numerica = modelo_carregado.predict(X_novo_escalonado)[0]
    
    return le_y_carregado.inverse_transform([previsao_numerica])[0]

cliente_exemplo = {
    'age': 30, 'job': 'unemployed', 'marital': 'married', 'education': 'primary',
    'default': 'no', 'balance': 1787, 'housing': 'no', 'loan': 'no',
    'contact': 'cellular', 'day': 19, 'month': 'oct', 'duration': 79,
    'campaign': 1, 'pdays': -1, 'previous': 0, 'poutcome': 'unknown'
}

resultado = modulo_de_inferencia(cliente_exemplo)
print("\n=== TESTANDO A INFERÊNCIA ===")
print(f"Previsão para o cliente exemplo: '{resultado.upper()}'")