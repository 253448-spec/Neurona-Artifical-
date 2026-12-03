"""Punto de entrada del simulador de la neurona lineal.

Proyecto final de Calculo de varias variables, opcion A.
main.py coordina: no calcula derivadas ni entrena por su cuenta.

Modulos del equipo:
  calculo_vectorial.py (Emmanuel): datos, perdida MSE, gradiente numerico
      y descenso del gradiente.
  graficas.py (Carlos): las tres figuras a 300 DPI en latex/figuras/.

Ejecucion (desde la raiz del repositorio, con el entorno activo):
  python main.py
"""

import sys

import numpy as np

from calculo_vectorial import (
    comprobar_teorema,
    comparar_tasas,
    derivada_direccional,
    descenso_gradiente,
    generar_datos,
    gradiente,
    gradiente_analitico,
    perdida_mse,
    perdida_mse_vectorizada,
)
from graficas import (
    graficar_convergencia,
    graficar_curvas_nivel,
    graficar_superficie_3d,
)


# ---------------------------------------------------------------------------
# Parametros del experimento (unico lugar donde se cambian)
# ---------------------------------------------------------------------------
# Datos sinteticos: latencia (ms) = W_REAL * carga + B_REAL + ruido.
# La carga va de 0 a 100 y la latencia queda entre 20 y 70 ms.
W_REAL = 0.5
B_REAL = 20.0
RUIDO = 2.0          # desviacion estandar del ruido anadido a la latencia
N_DATOS = 200
SEMILLA = 42         # misma semilla -> mismos datos y mismos resultados
X_MIN = 0.0
X_MAX = 100.0

# Punto inicial, direccion de prueba y entrenamiento.
P0 = (0.0, 0.0)      # lejos del optimo (0.5, 20) para ver la trayectoria
V = (1.0, 1.0)       # direccion de prueba para la derivada direccional
ALPHA = 2e-4         # tasa adecuada: converge por tolerancia (~93 000 it., ~5 s)
H = 1e-5             # paso de las diferencias finitas centradas
TOLERANCIA = 1e-3    # paro cuando ||gradiente L|| < TOLERANCIA
MAX_ITER = 200000    # limite de seguridad (el caso base usa ~93 000)

# Comparacion de tasas para la Figura 3: pequena, adecuada y demasiado
# grande (5e-4 diverge; el limite de estabilidad es ~3e-4).
ALPHAS_COMPARACION = [1e-5, 2e-4, 5e-4]
MAX_ITER_COMPARACION = 20000


MOTIVOS_PARO = {
    "tolerancia": "convergencia (||gradiente|| < tolerancia)",
    "maximo_iteraciones": "maximo de iteraciones (sin converger)",
    "divergencia": "divergencia (la perdida se desbordo)",
}


def _es_finito(valor):
    if isinstance(valor, (bool, np.bool_)):
        return False
    return isinstance(valor, (int, float, np.integer, np.floating)) and bool(
        np.isfinite(valor)
    )


def validar_parametros():
    """Valida los parametros antes de entrenar, con mensajes claros."""
    if not _es_finito(W_REAL) or not _es_finito(B_REAL):
        raise ValueError("W_REAL y B_REAL deben ser valores finitos.")
    if isinstance(N_DATOS, (bool, np.bool_)) or not isinstance(N_DATOS, (int, np.integer)) or N_DATOS <= 0:
        raise ValueError("N_DATOS debe ser un entero positivo.")
    if isinstance(SEMILLA, (bool, np.bool_)) or not isinstance(SEMILLA, (int, np.integer)) or SEMILLA < 0:
        raise ValueError("SEMILLA debe ser un entero no negativo.")
    if not _es_finito(RUIDO) or RUIDO < 0:
        raise ValueError("RUIDO debe ser un valor finito no negativo.")
    if not _es_finito(X_MIN) or not _es_finito(X_MAX) or X_MAX <= X_MIN:
        raise ValueError("Se necesita X_MIN < X_MAX, ambos finitos.")
    if not isinstance(P0, (tuple, list)) or len(P0) != 2 or not all(_es_finito(p) for p in P0):
        raise ValueError("P0 debe ser un punto (w0, b0) con valores finitos.")
    if not isinstance(V, (tuple, list)) or len(V) != 2 or not all(_es_finito(v) for v in V):
        raise ValueError("V debe ser un vector (v_w, v_b) con valores finitos.")
    if float(V[0]) == 0.0 and float(V[1]) == 0.0:
        raise ValueError("V no puede ser (0, 0) porque no se puede normalizar.")
    if not _es_finito(ALPHA) or ALPHA <= 0:
        raise ValueError("ALPHA debe ser un valor finito mayor que cero.")
    if not _es_finito(H) or H <= 0:
        raise ValueError("H debe ser un valor finito mayor que cero.")
    if not _es_finito(TOLERANCIA) or TOLERANCIA <= 0:
        raise ValueError("TOLERANCIA debe ser un valor finito mayor que cero.")
    if isinstance(MAX_ITER, (bool, np.bool_)) or not isinstance(MAX_ITER, (int, np.integer)) or MAX_ITER <= 0:
        raise ValueError("MAX_ITER debe ser un entero positivo.")
    if (
        isinstance(MAX_ITER_COMPARACION, (bool, np.bool_))
        or not isinstance(MAX_ITER_COMPARACION, (int, np.integer))
        or MAX_ITER_COMPARACION <= 0
    ):
        raise ValueError("MAX_ITER_COMPARACION debe ser un entero positivo.")
    if not isinstance(ALPHAS_COMPARACION, (tuple, list)) or len(ALPHAS_COMPARACION) < 2:
        raise ValueError("ALPHAS_COMPARACION necesita al menos dos tasas.")
    tasas_vistas = set()
    for alpha in ALPHAS_COMPARACION:
        if not _es_finito(alpha) or alpha <= 0:
            raise ValueError(
                "Todas las tasas de ALPHAS_COMPARACION deben ser finitas y positivas."
            )
        tasa_float = float(alpha)
        if tasa_float in tasas_vistas:
            raise ValueError(
                "ALPHAS_COMPARACION no debe contener tasas duplicadas o equivalentes."
            )
        tasas_vistas.add(tasa_float)


def _construir_funcion_perdida(x, y):
    """Devuelve L(w, b) como funcion vectorizada de w y b.

    graficas.py exige que funcion_perdida acepte escalares Y arreglos de
    NumPy (la evalua sobre mallas). Desde el 30 nov 2026 el modulo de
    Emmanuel trae perdida_mse_vectorizada, que hace exactamente eso:
    el mismo MSE, evaluado sobre escalares o arreglos de (w, b).
    Verificado: coincide con perdida_mse hasta 10 decimales.
    """

    def funcion_perdida(w, b):
        return perdida_mse_vectorizada(x, y, w, b)

    return funcion_perdida


def _construir_funcion_gradiente(x, y):
    """Devuelve el gradiente numerico como funcion de dos escalares (w, b)."""

    def funcion_gradiente(w, b):
        g = gradiente(x, y, float(w), float(b), H)
        return float(g[0]), float(g[1])

    return funcion_gradiente


def main():
    validar_parametros()

    print("Neurona lineal: carga del servidor -> latencia")
    print(
        f"Datos: n={N_DATOS}, w_real={W_REAL}, b_real={B_REAL}, ruido={RUIDO}, "
        f"semilla={SEMILLA}, x en [{X_MIN}, {X_MAX}]"
    )
    print(
        f"P0={P0}, v={V}, alpha={ALPHA}, h={H}, tolerancia={TOLERANCIA}, "
        f"max_iter={MAX_ITER}"
    )

    x, y = generar_datos(N_DATOS, W_REAL, B_REAL, RUIDO, SEMILLA, X_MIN, X_MAX)
    perdida_inicial = perdida_mse(x, y, P0[0], P0[1])
    print(f"\nPerdida inicial L(P0) = {perdida_inicial:.4f}")

    # Gradiente numerico contra analitico en el punto inicial.
    g_num = gradiente(x, y, P0[0], P0[1], H)
    g_ana = gradiente_analitico(x, y, P0[0], P0[1])
    print(f"Gradiente numerico en P0 = ({g_num[0]:.2f}, {g_num[1]:.2f})")
    print(f"Gradiente analitico en P0 = ({g_ana[0]:.2f}, {g_ana[1]:.2f})")

    direccional = derivada_direccional(x, y, P0[0], P0[1], H, V)
    u = direccional["u"]
    print(f"Direccion unitaria u = ({u[0]:.4f}, {u[1]:.4f})")
    print(
        f"Gradiente en P0 = ({direccional['gradiente'][0]:.2f}, "
        f"{direccional['gradiente'][1]:.2f}), "
        f"||gradiente|| = {direccional['norma_gradiente']:.2f}"
    )
    print(f"Derivada direccional D_u L(P0) = {direccional['derivada']:.2f}")

    teorema = comprobar_teorema(x, y, P0[0], P0[1], H, SEMILLA)
    estado = "CUMPLE" if teorema["cumple"] else "NO CUMPLE"
    print(
        f"Comprobacion del teorema (-||grad|| <= D_u L <= ||grad||): {estado} "
        f"({teorema['cantidad']} direcciones aleatorias)"
    )

    print("\nEntrenando...")
    resultado = descenso_gradiente(
        x, y, P0[0], P0[1], ALPHA, H, TOLERANCIA, MAX_ITER
    )
    print(f"Parametros obtenidos: w = {resultado['w']:.4f}, b = {resultado['b']:.4f}")
    print(
        f"Perdida inicial = {resultado['perdida_inicial']:.4f}, "
        f"perdida final = {resultado['perdida_final']:.4f}"
    )
    print(f"Iteraciones = {resultado['iteraciones']}")
    print(f"Motivo de paro: {MOTIVOS_PARO[resultado['motivo_paro']]}")

    historial = np.column_stack(
        [resultado["w_hist"], resultado["b_hist"], resultado["perdida_hist"]]
    )

    print("\nComparando tasas de aprendizaje...")
    comparacion = comparar_tasas(
        x, y, P0[0], P0[1], ALPHAS_COMPARACION, H, TOLERANCIA, MAX_ITER_COMPARACION
    )
    historiales_por_alpha = {}
    for alpha in ALPHAS_COMPARACION:
        tasa_float = float(alpha)
        res = comparacion[str(tasa_float)]
        print(
            f"  alpha={tasa_float:g}: motivo={MOTIVOS_PARO[res['motivo_paro']]}, "
            f"iteraciones={res['iteraciones']}, "
            f"perdida final={res['perdida_final']:.4f}"
        )
        historiales_por_alpha[tasa_float] = np.column_stack(
            [res["w_hist"], res["b_hist"], res["perdida_hist"]]
        )

    funcion_perdida = _construir_funcion_perdida(x, y)
    funcion_gradiente = _construir_funcion_gradiente(x, y)

    print("\nGenerando figuras...")
    ruta_1 = graficar_superficie_3d(funcion_perdida, historial)
    ruta_2 = graficar_curvas_nivel(
        funcion_perdida, funcion_gradiente, historial, P0, u
    )
    # Escala logaritmica cuando todas las perdidas son estrictamente positivas
    # (la tasa divergente llega a ~4e9 y en escala lineal aplastaria las otras
    # curvas). Si se prueba un ajuste exacto sin ruido con L=0, usa lineal.
    usar_escala_log = all(
        bool(np.all(hist[:, 2] > 0)) for hist in historiales_por_alpha.values()
    )
    ruta_3 = graficar_convergencia(
        historiales_por_alpha, escala_logaritmica=usar_escala_log
    )
    print(f"  Figura 1: {ruta_1}")
    print(f"  Figura 2: {ruta_2}")
    print(f"  Figura 3: {ruta_3}")

    print(
        "\nListo. Repite la ejecucion con la misma semilla para obtener "
        "los mismos resultados."
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as err:
        print(f"Error de entrada: {err}")
        sys.exit(1)
