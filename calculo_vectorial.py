"""Modulo de calculo vectorial y optimizacion para la neurona lineal.

Contiene las funciones matematicas del proyecto: generacion de datos,
prediccion lineal, perdida MSE, derivadas parciales con diferencias
finitas centradas, vector gradiente, derivada direccional y descenso
del gradiente.
"""

import numpy as np


def _es_numero_real_finito(valor, nombre: str) -> float:
    """Convierte un escalar real finito y rechaza bool/strings/arrays ambiguos."""
    if isinstance(valor, (bool, np.bool_)):
        raise ValueError(f"{nombre} debe ser un numero real, no un booleano.")
    try:
        arreglo = np.asarray(valor)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{nombre} debe ser un numero real finito.") from err
    if arreglo.ndim != 0 or np.issubdtype(arreglo.dtype, np.complexfloating):
        raise ValueError(f"{nombre} debe ser un numero real finito.")
    try:
        numero = float(arreglo)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{nombre} debe ser un numero real finito.") from err
    if not np.isfinite(numero):
        raise ValueError(f"{nombre} debe ser un numero real finito.")
    return numero


def _validar_paso_representable(w: float, b: float, h: float) -> None:
    """Evita que h se pierda al perturbar w o b por redondeo binario."""
    h_numero = _es_numero_real_finito(h, "h")
    if h_numero <= 0:
        raise ValueError("h debe ser un valor finito mayor que cero.")

    epsilon = np.finfo(float).eps
    escala = max(1.0, abs(float(w)), abs(float(b)))
    minimo_representable = epsilon * escala
    if h_numero <= minimo_representable:
        raise ValueError(
            "h es demasiado pequeno para representar perturbaciones distintas de w y b; "
            "aumenta h a un valor moderado como 1e-5 o 1e-6."
        )


def _validar_datos(x, y):
    """Valida y convierte x e y a arreglos unidimensionales de NumPy."""
    try:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("x e y deben contener unicamente valores numericos.") from err

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x e y deben ser arreglos unidimensionales.")
    if x_arr.size == 0:
        raise ValueError("x e y no pueden estar vacios.")
    if x_arr.shape != y_arr.shape:
        raise ValueError("x e y deben contener la misma cantidad de muestras.")
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("x e y no pueden contener valores NaN o infinitos.")

    return x_arr, y_arr


def generar_datos(
    n: int,
    w_real: float,
    b_real: float,
    ruido: float,
    semilla: int,
    x_min: float = 0.0,
    x_max: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera datos sinteticos para la relacion lineal y = w*x + b con ruido."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n debe ser un entero positivo.")
    if isinstance(semilla, (bool, np.bool_)) or not isinstance(semilla, (int, np.integer)) or semilla < 0:
        raise ValueError("semilla debe ser un entero no negativo.")

    ruido = _es_numero_real_finito(ruido, "ruido")
    x_min = _es_numero_real_finito(x_min, "x_min")
    x_max = _es_numero_real_finito(x_max, "x_max")
    w_real = _es_numero_real_finito(w_real, "w_real")
    b_real = _es_numero_real_finito(b_real, "b_real")

    n = int(n)
    semilla = int(semilla)
    if ruido < 0:
        raise ValueError("ruido debe ser un valor finito no negativo.")
    if x_max <= x_min:
        raise ValueError("El rango de x debe ser finito y cumplir x_max > x_min.")

    # Generador local para mantener la reproducibilidad sin alterar el estado global
    rng = np.random.default_rng(semilla)
    x = rng.uniform(x_min, x_max, size=n)
    errores = rng.normal(loc=0.0, scale=ruido, size=n)
    y = w_real * x + b_real + errores
    return x, y


def predecir(x, w: float, b: float) -> np.ndarray:
    """Calcula la prediccion del modelo lineal: y_hat = w*x + b."""
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    try:
        x_arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("x debe contener unicamente valores numericos.") from err
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x no puede contener valores NaN o infinitos.")
    return w * x_arr + b


def _calcular_mse(x_arr: np.ndarray, y_arr: np.ndarray, w: float, b: float) -> float:
    """Calculo directo del MSE sobre arreglos de NumPy ya validados."""
    residuos = y_arr - (w * x_arr + b)
    return float(np.mean(residuos**2))


def perdida_mse(x, y, w: float, b: float) -> float:
    """Calcula el Error Cuadratico Medio (MSE) de la neurona lineal."""
    x_arr, y_arr = _validar_datos(x, y)
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    return _calcular_mse(x_arr, y_arr, w, b)


def perdida_mse_vectorizada(x, y, w, b) -> float | np.ndarray:
    """Evalua el MSE en escalares o arreglos compatibles de w y b.

    El promedio siempre se calcula sobre las observaciones. Para arreglos de
    parametros, la forma del resultado es la forma comun de broadcasting de
    w y b; cada posicion contiene el MSE de ese par (w, b).
    """
    x_arr, y_arr = _validar_datos(x, y)
    try:
        w_arr = np.asarray(w, dtype=float)
        b_arr = np.asarray(b, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("w y b deben contener unicamente valores numericos.") from err

    try:
        w_arr, b_arr = np.broadcast_arrays(w_arr, b_arr)
    except ValueError as err:
        raise ValueError("w y b deben tener formas compatibles para broadcasting.") from err

    if w_arr.size == 0:
        raise ValueError("w y b no pueden estar vacios.")
    if not np.all(np.isfinite(w_arr)) or not np.all(np.isfinite(b_arr)):
        raise ValueError("w y b deben contener unicamente valores finitos.")

    # El eje agregado separa los puntos (w, b) de las observaciones (x, y).
    residuos = y_arr - (w_arr[..., np.newaxis] * x_arr + b_arr[..., np.newaxis])
    perdidas = np.mean(residuos**2, axis=-1)
    if perdidas.ndim == 0:
        return float(perdidas)
    return perdidas


def derivada_parcial_w(x, y, w: float, b: float, h: float) -> float:
    """Aproxima dL/dw usando diferencias finitas centradas."""
    x_arr, y_arr = _validar_datos(x, y)
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    h = _es_numero_real_finito(h, "h")
    if h <= 0:
        raise ValueError("h debe ser un valor finito mayor que cero.")
    _validar_paso_representable(w, b, h)

    # Formula centrada: [L(w+h, b) - L(w-h, b)] / (2h)
    l_mas = _calcular_mse(x_arr, y_arr, w + h, b)
    l_menos = _calcular_mse(x_arr, y_arr, w - h, b)
    return float((l_mas - l_menos) / (2.0 * h))


def derivada_parcial_b(x, y, w: float, b: float, h: float) -> float:
    """Aproxima dL/db usando diferencias finitas centradas."""
    x_arr, y_arr = _validar_datos(x, y)
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    h = _es_numero_real_finito(h, "h")
    if h <= 0:
        raise ValueError("h debe ser un valor finito mayor que cero.")
    _validar_paso_representable(w, b, h)

    # Formula centrada: [L(w, b+h) - L(w, b-h)] / (2h)
    l_mas = _calcular_mse(x_arr, y_arr, w, b + h)
    l_menos = _calcular_mse(x_arr, y_arr, w, b - h)
    return float((l_mas - l_menos) / (2.0 * h))


def gradiente(x, y, w: float, b: float, h: float) -> np.ndarray:
    """Calcula el vector gradiente numerico: grad L = [dL/dw, dL/db]."""
    x_arr, y_arr = _validar_datos(x, y)
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    h = _es_numero_real_finito(h, "h")
    if h <= 0:
        raise ValueError("h debe ser un valor finito mayor que cero.")
    _validar_paso_representable(w, b, h)

    # Evaluacion con diferencias finitas centradas
    dw = (_calcular_mse(x_arr, y_arr, w + h, b) - _calcular_mse(x_arr, y_arr, w - h, b)) / (2.0 * h)
    db = (_calcular_mse(x_arr, y_arr, w, b + h) - _calcular_mse(x_arr, y_arr, w, b - h)) / (2.0 * h)
    return np.array([float(dw), float(db)])


def gradiente_analitico(x, y, w: float, b: float) -> np.ndarray:
    """Calcula el gradiente exacto usando las formulas analiticas del MSE."""
    x_arr, y_arr = _validar_datos(x, y)
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")

    residuos = y_arr - (w * x_arr + b)
    n = x_arr.size
    dw = float(-2.0 * np.sum(x_arr * residuos) / n)
    db = float(-2.0 * np.sum(residuos) / n)
    return np.array([dw, db])


def normalizar_direccion(v) -> np.ndarray:
    """Normaliza un vector de direccion v = (v_w, v_b) sin overflow ni underflow."""
    if isinstance(v, (list, tuple)) and any(isinstance(c, (bool, np.bool_)) for c in v):
        raise ValueError("v debe contener numeros reales, no booleanos.")
    try:
        arr_raw = np.asarray(v)
        if np.issubdtype(arr_raw.dtype, np.bool_) or np.issubdtype(arr_raw.dtype, np.complexfloating):
            raise ValueError("v debe contener unicamente numeros reales.")
        vec = np.asarray(arr_raw, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("v debe contener unicamente valores numericos.") from err

    if vec.ndim != 1 or vec.size != 2:
        raise ValueError("v debe ser un vector de dos componentes (v_w, v_b).")
    if np.issubdtype(vec.dtype, np.complexfloating):
        raise ValueError("v no puede contener componentes complejas.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("v no puede contener valores NaN o infinitos.")

    escala = float(np.max(np.abs(vec)))
    if escala == 0.0:
        raise ValueError("v no puede ser el vector (0, 0) porque no se puede normalizar.")

    # Escalar primero evita la suma de cuadrados desbordada o subdesbordada.
    vec_escalado = vec / escala
    norma_escalada = float(np.sqrt(np.dot(vec_escalado, vec_escalado)))
    if norma_escalada == 0.0 or not np.isfinite(norma_escalada):
        raise ValueError("No fue posible calcular una norma finita para v.")

    return vec_escalado / norma_escalada


def derivada_direccional(x, y, w: float, b: float, h: float, v) -> dict[str, object]:
    """Calcula la derivada direccional D_u L = grad L . u."""
    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    h = _es_numero_real_finito(h, "h")
    u = normalizar_direccion(v)
    grad = gradiente(x, y, w, b, h)
    derivada = float(np.dot(grad, u))
    return {
        "u": u,
        "gradiente": grad,
        "derivada": derivada,
        "norma_gradiente": float(np.hypot(grad[0], grad[1])),
    }


def comprobar_teorema(
    x,
    y,
    w: float,
    b: float,
    h: float,
    semilla: int,
    cantidad: int = 100,
    tolerancia: float = 1e-8,
) -> dict[str, object]:
    """Comprueba el teorema: -||grad L|| <= D_u L <= ||grad L|| en direcciones aleatorias."""
    if isinstance(cantidad, (bool, np.bool_)) or not isinstance(cantidad, (int, np.integer)) or cantidad <= 0:
        raise ValueError("cantidad debe ser un entero positivo.")
    if isinstance(semilla, (bool, np.bool_)) or not isinstance(semilla, (int, np.integer)) or semilla < 0:
        raise ValueError("semilla debe ser un entero no negativo.")
    tolerancia = _es_numero_real_finito(tolerancia, "tolerancia")
    if tolerancia < 0:
        raise ValueError("tolerancia debe ser un valor finito no negativo.")

    cantidad = int(cantidad)
    semilla = int(semilla)

    w = _es_numero_real_finito(w, "w")
    b = _es_numero_real_finito(b, "b")
    h = _es_numero_real_finito(h, "h")
    grad = gradiente(x, y, w, b, h)
    norma = float(np.hypot(grad[0], grad[1]))
    rng = np.random.default_rng(semilla)

    casos = []
    cumple = True
    for _ in range(cantidad):
        vec = rng.normal(size=2)
        norma_vec = np.linalg.norm(vec)
        if norma_vec == 0.0:
            continue
        u = vec / norma_vec
        d_u = float(np.dot(grad, u))
        dentro = (-norma - tolerancia) <= d_u <= (norma + tolerancia)
        if not dentro:
            cumple = False
        casos.append(
            {
                "derivada": d_u,
                "limite_inferior": -norma,
                "limite_superior": norma,
                "cumple": dentro,
            }
        )

    return {
        "cumple": cumple,
        "norma_gradiente": norma,
        "cantidad": len(casos),
        "casos": casos,
    }


def descenso_gradiente(
    x,
    y,
    w_inicial: float,
    b_inicial: float,
    alpha: float,
    h: float,
    tolerancia: float,
    max_iter: int,
    factor_divergencia: float = 1e6,
) -> dict[str, object]:
    """Entrena la neurona ajustando w y b mediante descenso del gradiente."""
    x_arr, y_arr = _validar_datos(x, y)
    w_inicial = _es_numero_real_finito(w_inicial, "w_inicial")
    b_inicial = _es_numero_real_finito(b_inicial, "b_inicial")
    alpha = _es_numero_real_finito(alpha, "alpha")
    h = _es_numero_real_finito(h, "h")
    tolerancia = _es_numero_real_finito(tolerancia, "tolerancia")
    factor_divergencia = _es_numero_real_finito(factor_divergencia, "factor_divergencia")

    if alpha <= 0:
        raise ValueError("alpha debe ser un valor finito mayor que cero.")
    if h <= 0:
        raise ValueError("h debe ser un valor finito mayor que cero.")
    if tolerancia <= 0:
        raise ValueError("tolerancia debe ser un valor finito mayor que cero.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
        raise ValueError("max_iter debe ser un entero positivo.")
    if factor_divergencia <= 1:
        raise ValueError("factor_divergencia debe ser un valor finito mayor que uno.")

    max_iter = int(max_iter)
    _validar_paso_representable(w_inicial, b_inicial, h)

    w = float(w_inicial)
    b = float(b_inicial)
    perdida_inicial = _calcular_mse(x_arr, y_arr, w, b)

    historial_w = [w]
    historial_b = [b]
    historial_perdida = [perdida_inicial]

    # Umbral para detectar si el algoritmo se desborda por una tasa alpha excesiva
    umbral_divergencia = max(factor_divergencia * perdida_inicial, 1e6)

    motivo_paro = "maximo_iteraciones"
    convergio = False
    divergio = False
    iteraciones = 0

    for _ in range(max_iter):
        # Gradiente en el punto actual con diferencias finitas centradas
        dw = (_calcular_mse(x_arr, y_arr, w + h, b) - _calcular_mse(x_arr, y_arr, w - h, b)) / (2.0 * h)
        db = (_calcular_mse(x_arr, y_arr, w, b + h) - _calcular_mse(x_arr, y_arr, w, b - h)) / (2.0 * h)
        norma_grad = float(np.hypot(dw, db))

        # Criterio de convergencia: ||grad L|| < tolerancia
        if norma_grad < tolerancia:
            convergio = True
            motivo_paro = "tolerancia"
            break

        # Paso de actualizacion: P_{k+1} = P_k - alpha * grad L
        candidato_w = w - alpha * dw
        candidato_b = b - alpha * db

        if not np.isfinite(candidato_w) or not np.isfinite(candidato_b):
            divergio = True
            motivo_paro = "divergencia"
            break

        perdida_actual = _calcular_mse(x_arr, y_arr, candidato_w, candidato_b)
        if not np.isfinite(perdida_actual):
            divergio = True
            motivo_paro = "divergencia"
            break

        w = float(candidato_w)
        b = float(candidato_b)
        iteraciones += 1
        historial_w.append(w)
        historial_b.append(b)
        historial_perdida.append(perdida_actual)

        # Criterio de divergencia
        if perdida_actual > umbral_divergencia:
            divergio = True
            motivo_paro = "divergencia"
            break

    # Gradiente en el ultimo punto alcanzado
    dw_fin = (_calcular_mse(x_arr, y_arr, w + h, b) - _calcular_mse(x_arr, y_arr, w - h, b)) / (2.0 * h)
    db_fin = (_calcular_mse(x_arr, y_arr, w, b + h) - _calcular_mse(x_arr, y_arr, w, b - h)) / (2.0 * h)
    gradiente_final = np.array([float(dw_fin), float(db_fin)])

    return {
        "w": w,
        "b": b,
        "w_hist": np.array(historial_w),
        "b_hist": np.array(historial_b),
        "perdida_hist": np.array(historial_perdida),
        "perdida_inicial": perdida_inicial,
        "perdida_final": historial_perdida[-1],
        "gradiente_final": gradiente_final,
        "norma_gradiente_final": float(np.linalg.norm(gradiente_final)),
        "iteraciones": iteraciones,
        "motivo_paro": motivo_paro,
        "convergio": convergio,
        "divergio": divergio,
    }


def comparar_tasas(
    x,
    y,
    w_inicial: float,
    b_inicial: float,
    alphas: list[float],
    h: float,
    tolerancia: float,
    max_iter: int,
    factor_divergencia: float = 1e6,
) -> dict[str, dict[str, object]]:
    """Ejecuta el descenso del gradiente para distintas tasas de aprendizaje alpha."""
    if not isinstance(alphas, (list, tuple)) or len(alphas) == 0:
        raise ValueError("alphas debe ser una lista no vacia de tasas.")

    tasas = set()
    resultados = {}
    for alpha in alphas:
        alpha_numero = _es_numero_real_finito(alpha, "alpha")
        if alpha_numero <= 0:
            raise ValueError("Todas las tasas alpha deben ser mayores que cero.")
        if alpha_numero in tasas:
            raise ValueError("alphas contiene tasas equivalentes o duplicadas.")
        tasas.add(alpha_numero)

        res = descenso_gradiente(
            x=x,
            y=y,
            w_inicial=w_inicial,
            b_inicial=b_inicial,
            alpha=alpha_numero,
            h=h,
            tolerancia=tolerancia,
            max_iter=max_iter,
            factor_divergencia=factor_divergencia,
        )
        resultados[str(alpha_numero)] = res
    return resultados
