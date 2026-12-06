import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cloudpickle
import pandas as pd


def predecir_lote(ruta_modelo, ruta_entrada, ruta_salida, ruta_bitacora):
    with ruta_modelo.open("rb") as archivo:
        artefacto = cloudpickle.load(archivo)

    modelo = artefacto["pipeline"]
    version = artefacto["version"]
    entrada = pd.read_csv(ruta_entrada)

    requeridas = list(modelo.feature_names_in_)
    columnas_entrada = [*requeridas, "id_caso"]
    faltantes = sorted(set(columnas_entrada) - set(entrada.columns))

    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV: {faltantes}")

    if entrada.empty:
        raise ValueError("El CSV de entrada no contiene casos.")

    if entrada["id_caso"].isna().any() or entrada["id_caso"].duplicated().any():
        raise ValueError("id_caso debe estar completo y ser único en el lote.")
    posicion_churn = list(modelo.classes_).index(1)
    predicciones = []

    with ruta_bitacora.open("a", encoding="utf-8") as bitacora:
        for posicion, id_caso in enumerate(entrada["id_caso"]):
            caso = entrada.iloc[[posicion]][requeridas]
            inicio = perf_counter()
            probabilidad = float(modelo.predict_proba(caso)[0, posicion_churn])
            clase = int(modelo.predict(caso)[0])
            tiempo_ms = (perf_counter() - inicio) * 1000

            resultado = {
                "id_caso": str(id_caso),
                "probabilidad_abandono": probabilidad,
                "prediccion": clase,
                "version_modelo": version,
            }
            predicciones.append(resultado)

            registro = {
                **resultado,
                "fecha_hora_utc": datetime.now(timezone.utc).isoformat(),
                "tiempo_ms": round(tiempo_ms, 3),
                "resumen_entrada": {
                    "cantidad_predictores": len(requeridas),
                    "cantidad_faltantes": int(caso.isna().sum().sum()),
                    "tipo_membresia": caso["Membership_Type"].fillna("faltante").iat[0],
                },
            }
            bitacora.write(json.dumps(registro, ensure_ascii=False) + "\n")

    pd.DataFrame(predicciones).to_csv(ruta_salida, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--bitacora", type=Path, required=True)
    args = parser.parse_args()

    predecir_lote(args.modelo, args.entrada, args.salida, args.bitacora)
